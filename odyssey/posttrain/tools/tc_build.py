#!/usr/bin/env python3
"""tc_build.py OUT_DIR: function-calling training rows from public data, in one format, strictly validated.

Sources (/data/pt/tools/raw, tc_fetch.py): Hermes function calling v1 (single / multi turn, glaive 5k subset, JSON-mode sets), ToolACE,
glaive function calling v2 (a sample), When2Call train (call / ask for the missing parameter / say it cannot be done).
Every conversation becomes {"tools": [OpenAI-style function definitions], "messages": [...]} with assistant "tool_calls" as
[{"name", "arguments": dict}] and tool results as "tool" messages, then is rendered with OdyRenderer.render_tools (the layout of
compat/chat_template.jinja). A conversation is DROPPED unless all of this holds (counted per source and reason):
  * the tool list parses and every parameter schema is a valid JSON Schema (types dict/float/bool/str/int/list/tuple/any are normalised);
  * every call names a listed function, its arguments are a JSON object, contain no parameter the schema does not list, and pass
    jsonschema validation against the function's parameters (required fields, types, enums);
  * JSON-mode rows: the answer parses and validates against the row's schema;
  * the shape is sound (starts with the user, every call turn is followed by its results, ends with an assistant message);
  * no 13-gram overlap with the BFCL or When2Call test questions; at most MAX_LEN tokens.
Also writes When2Call preference pairs (chosen / rejected) for DPO. 1 conversation in 200 goes to dev."""
import ast, collections, hashlib, json, os, random, re, sys
sys.path.insert(0, "/data/pt/data"); sys.path.insert(0, "/opt/posttrain_v1/code")
import jsonschema
from ody_chat import OdyRenderer
from decontam import grams
RAW = "/data/pt/tools/raw"; OUT = sys.argv[1]; MAX_LEN = 4096; os.makedirs(OUT, exist_ok=True); R = OdyRenderer()
TYPE = {"dict": "object", "float": "number", "bool": "boolean", "str": "string", "int": "integer", "list": "array", "tuple": "array", "double": "number", "long": "integer",
        "String": "string", "Boolean": "boolean", "char": "string", "byte": "integer", "short": "integer", "ArrayList": "array", "HashMap": "object", "Array": "array"}
JSON_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
st = collections.Counter()


def norm_type(v):
    """Python-style type strings of some sets ("str, optional", "List[int]", "Tuple[float, float]", "Dict") -> (JSON Schema type or None, items)."""
    b = v.split(",")[0].strip() if not re.match(r"(?i)(list|tuple|set|dict|union|optional|callable)\b", v.strip()) else v.strip()
    m = re.match(r"(?i)optional\[(.*)\]$", b)
    if m: b = m.group(1).strip()
    if b in JSON_TYPES: return b, None
    if b in TYPE: return TYPE[b], None
    m = re.match(r"(?i)(list|tuple|set)(?:\[(.*)\])?$", b)
    if m:
        inner = (m.group(2) or "").split(",")[0].strip() if m.group(1).lower() != "tuple" else (m.group(2) or "").split(",")[0].strip()
        it = norm_type(inner)[0] if inner and "[" not in inner else None
        return "array", ({"type": it} if it else None)
    if re.match(r"(?i)dict\b", b): return "object", None
    return None, None                                             # any, Callable, Union[...]: no type constraint


def norm_schema(s):
    if isinstance(s, list): return [norm_schema(x) for x in s]
    if not isinstance(s, dict): return s
    o = {}
    for k, v in s.items():
        if k == "type" and not isinstance(v, (str, list)): continue
        if k == "type" and isinstance(v, str):
            v, items = norm_type(v)
            if v is None: continue
            if items and "items" not in s: o["items"] = items
        elif k in ("properties", "items", "additionalProperties", "anyOf", "oneOf", "allOf"): v = norm_schema(v) if not (k == "properties" and isinstance(v, dict)) else {a: norm_schema(b) for a, b in v.items()}
        elif k == "required" and not isinstance(v, list): continue             # some sets put "required": true on a property
        o[k] = v
    return o


def norm_tool(t):
    """-> OpenAI-style {"type": "function", "function": {"name", "description", "parameters"}} or None."""
    if isinstance(t, str):
        try: t = json.loads(t)
        except Exception: return None
    f = t.get("function", t) if isinstance(t, dict) else None
    if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"].strip(): return None
    p = norm_schema(f.get("parameters") or {"type": "object", "properties": {}})
    if not isinstance(p, dict): return None
    if p.get("type") != "object" or not isinstance(p.get("properties", {}), dict): p = {"type": "object", "properties": p.get("properties") if isinstance(p.get("properties"), dict) else {}}
    for k, v in list(p.get("properties", {}).items()):
        if isinstance(v, dict) and v.get("required") is True: v.pop("required"); p.setdefault("required", []).append(k)
    try: jsonschema.Draft7Validator.check_schema(p)
    except Exception: return None
    return {"type": "function", "function": {"name": f["name"].strip().replace(" ", "_"), "description": str(f.get("description") or "").strip(), "parameters": p}}


def check_calls(calls, tools):
    by = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    for c in calls:
        if c["name"] not in by: return "call_unknown_function"
        if not isinstance(c["arguments"], dict): return "call_arguments_not_object"
        if set(c["arguments"]) - set(by[c["name"]].get("properties", {})): return "call_unlisted_parameter"
        try: jsonschema.Draft7Validator(by[c["name"]]).validate(c["arguments"])
        except Exception: return "call_fails_schema"
    return None


def raw_json_objects(text):
    dec = json.JSONDecoder(); out = []; i = 0
    while True:
        i = text.find("{", i)
        if i < 0: return out
        try: o, j = dec.raw_decode(text, i); out.append(o); i = j
        except Exception: i += 1


def hermes(file, cap=10**9):
    for r in json.load(open(f"{RAW}/hermes/{file}"))[:cap]:
        try: tools = json.loads(r["tools"]) if isinstance(r.get("tools"), str) else r.get("tools")
        except Exception: yield r["id"], None, None, "tools_not_json"; continue
        msgs = []; bad = None
        for m in r["conversations"]:
            v = m["value"]
            if m["from"] == "system": continue                               # the set's own prompt is replaced by the template's system block
            if m["from"] == "human": msgs.append(dict(role="user", content=v.strip()))
            elif m["from"] == "gpt":
                blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", v, re.S); calls = []
                for b in blocks:
                    try: o = json.loads(b)
                    except Exception:
                        try: o = ast.literal_eval(b)
                        except Exception: bad = "call_not_parseable"; break
                    if not isinstance(o, dict) or "name" not in o: bad = "call_not_parseable"; break
                    a = o.get("arguments", {})
                    if isinstance(a, str):
                        try: a = json.loads(a)
                        except Exception: bad = "call_not_parseable"; break
                    calls.append(dict(name=str(o["name"]).strip().replace(" ", "_"), arguments=a))
                text = re.sub(r"<tool_call>.*?</tool_call>", "", v, flags=re.S).strip()
                if "<tool_call>" in text: bad = "call_not_parseable"
                msgs.append(dict(role="assistant", content=text, **({"tool_calls": calls} if calls else {})))
            elif m["from"] == "tool":
                for b in re.findall(r"<tool_response>\s*(.*?)\s*</tool_response>", v, re.S) or [v.strip()]: msgs.append(dict(role="tool", content=b))
        yield r["id"], tools, msgs, bad


def hermes_json(file):
    for r in json.load(open(f"{RAW}/hermes/{file}")):
        c = r["conversations"]
        if len(c) != 3 or [m["from"] for m in c] != ["system", "human", "gpt"]: yield r["id"], None, None, "shape"; continue
        ans = c[2]["value"].strip(); ans2 = re.sub(r"^```(?:json)?\s*|\s*```$", "", ans)
        try:
            jsonschema.Draft7Validator(json.loads(r["schema"])).validate(json.loads(ans2))
        except Exception: yield r["id"], None, None, "json_answer_fails_schema"; continue
        yield r["id"], [], [dict(role="system", content=c[0]["value"].strip()), dict(role="user", content=c[1]["value"].strip()), dict(role="assistant", content=ans)], None


def toolace():
    for k, r in enumerate(json.load(open(f"{RAW}/toolace/data.json"))):
        s = r["system"]; i = s.find("invoke:")
        try: tools, _ = json.JSONDecoder().raw_decode(s, s.index("[", i) if i >= 0 else s.index("[{"))
        except Exception: yield f"toolace-{k}", None, None, "tools_not_json"; continue
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools): yield f"toolace-{k}", None, None, "tools_not_json"; continue
        msgs = []; bad = None
        for m in r["conversations"]:
            v = m["value"].strip()
            if m["from"] == "user": msgs.append(dict(role="user", content=v))
            elif m["from"] == "tool": msgs.append(dict(role="tool", content=v))
            else:
                if v.startswith("[") and v.endswith("]") and "(" in v:      # [Name One(a=1), name2(b="x")]
                    calls = []
                    for part in re.split(r"\)\s*,\s*(?=[A-Za-z_][^()=,\[\]]*\()", v[1:-1]):
                        part = part if part.endswith(")") else part + ")"; name, _, args = part.partition("(")
                        try:
                            node = ast.parse("f(" + args[:-1] + ")", mode="eval").body
                            if node.args: raise ValueError
                            calls.append(dict(name=name.strip().replace(" ", "_"), arguments={kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}))
                        except Exception: bad = "call_not_parseable"; break
                    msgs.append(dict(role="assistant", content="", tool_calls=calls))
                else: msgs.append(dict(role="assistant", content=v))
        yield f"toolace-{k}", tools, msgs, bad


def glaive(cap):
    rows = json.load(open(f"{RAW}/glaive_v2/glaive-function-calling-v2.json")); rng = random.Random(7); idx = list(range(len(rows))); rng.shuffle(idx)
    for k in idx[:cap]:
        r = rows[k]; tools = raw_json_objects(r["system"]) if "following functions" in r["system"] else []
        parts = re.split(r"(?:^|\n+)\s*(USER|ASSISTANT|FUNCTION RESPONSE):\s", r["chat"]); msgs = []; bad = None
        for role, v in zip(parts[1::2], parts[2::2]):
            v = v.replace("<|endoftext|>", "").strip()
            if role == "USER": msgs.append(dict(role="user", content=v))
            elif role == "FUNCTION RESPONSE": msgs.append(dict(role="tool", content=v))
            elif "<functioncall>" in v:
                m = re.search(r'<functioncall>\s*\{\s*"name":\s*"([^"]+)",\s*"arguments":\s*\'(.*)\'\s*\}\s*$', v, re.S)
                try: args = json.loads(m.group(2)); msgs.append(dict(role="assistant", content=v.split("<functioncall>")[0].strip(), tool_calls=[dict(name=m.group(1).strip().replace(" ", "_"), arguments=args)]))
                except Exception: bad = "call_not_parseable"
            else: msgs.append(dict(role="assistant", content=v))
        yield f"glaive-{k}", tools, msgs, bad


def when2call():
    for k, l in enumerate(open(f"{RAW}/when2call/train/when2call_train_sft.jsonl")):
        r = json.loads(l); msgs = []; bad = None
        for m in r["messages"]:
            c = (m.get("content") or "").strip(); t = re.fullmatch(r"<TOOLCALL>\s*(\[.*\])\s*</TOOLCALL>", c, re.S)
            if m["role"] == "assistant" and t:
                try: msgs.append(dict(role="assistant", content="", tool_calls=[dict(name=str(x["name"]).replace(" ", "_"), arguments=x["arguments"]) for x in json.loads(t.group(1))]))
                except Exception: bad = "call_not_parseable"
            elif m["role"] == "assistant" and "TOOLCALL" in c: bad = "call_not_parseable"
            else: msgs.append(dict(role=m["role"], content=c))
        yield f"when2call-{k}", r["tools"], msgs, bad


# benchmark questions that training rows must not repeat
BENCH = set()
for f in os.listdir(f"{RAW}/bfcl"):
    if f.endswith(".json"):
        for l in open(f"{RAW}/bfcl/{f}"):
            try: q = json.loads(l).get("question")
            except Exception: continue
            for turn in (q if isinstance(q, list) else []):
                for m in (turn if isinstance(turn, list) else []): BENCH |= grams(str(m.get("content", "")))
for f in ("when2call_test_mcq.jsonl", "when2call_test_llm_judge.jsonl"):
    for l in open(f"{RAW}/when2call/test/{f}"): BENCH |= grams(json.loads(l).get("question", ""))

SOURCES = [("hermes_single", lambda: hermes("func-calling-singleturn.json")), ("hermes_multi", lambda: hermes("func-calling.json")), ("hermes_glaive5k", lambda: hermes("glaive-function-calling-5k.json")),
           ("hermes_json_agentic", lambda: hermes_json("json-mode-agentic.json")), ("hermes_json_single", lambda: hermes_json("json-mode-singleturn.json")),
           ("toolace", toolace), ("glaive_v2", lambda: glaive(24000)), ("when2call", when2call)]
rows = collections.Counter(); toks = collections.Counter(); ncalls = collections.Counter()
with open(f"{OUT}/train.jsonl", "w") as ft, open(f"{OUT}/dev.jsonl", "w") as fd, open(f"{OUT}/normalized.jsonl", "w") as fn:
    for src, gen in SOURCES:
        for rid, tools, msgs, bad in gen():
            st[f"{src}:in"] += 1
            def drop(why): st[f"{src}:drop_{why}"] += 1
            if bad or msgs is None: drop(bad or "shape"); continue
            tl = [norm_tool(t) for t in (tools or [])]
            if any(t is None for t in tl): drop("tool_definition_invalid"); continue
            if len({t["function"]["name"] for t in tl}) != len(tl): drop("duplicate_function_names"); continue
            roles = [m["role"] for m in msgs if m["role"] != "system"]
            if not roles or roles[0] != "user" or roles[-1] != "assistant" or any(not (m.get("content") or m.get("tool_calls")) for m in msgs): drop("shape"); continue
            ok = True
            for a, b in zip(msgs, msgs[1:] + [None]):
                if a.get("tool_calls") and b is not None and b["role"] != "tool": ok = False          # a call is followed by its results (or ends the conversation)
                if a["role"] == "tool" and b is not None and b["role"] not in ("tool", "assistant"): ok = False
                if a["role"] == "user" and (b is None or b["role"] != "assistant"): ok = False
            if not ok: drop("shape"); continue
            why = next((w for w in (check_calls(m["tool_calls"], tl) for m in msgs if m.get("tool_calls")) if w), None)
            if why: drop(why); continue
            if any(m.get("tool_calls") for m in msgs) and not tl: drop("call_without_tools"); continue
            if any(grams(m["content"]) & BENCH for m in msgs if m["role"] == "user"): drop("benchmark_overlap"); continue
            ids, mask = R.render_tools(msgs, tl)
            if len(ids) > MAX_LEN: drop("too_long"); continue
            row = dict(ids=ids, mask=mask, src="tc_" + src, id=str(rid), lang="en")
            dev = int(hashlib.sha256(str(rid).encode()).hexdigest()[:8], 16) % 200 == 0
            (fd if dev else ft).write(json.dumps(row) + "\n"); rows[row["src"] + (":dev" if dev else "")] += 1; toks[row["src"]] += len(ids)
            ncalls[row["src"]] += sum(len(m.get("tool_calls") or []) for m in msgs)
            fn.write(json.dumps(dict(id=str(rid), src=src, tools=tl, messages=msgs), ensure_ascii=False) + "\n")
# When2Call preference pairs: same question and tools, the better and the worse behaviour
np_ = 0
with open(f"{OUT}/pairs_when2call.jsonl", "w") as f:
    for k, l in enumerate(open(f"{RAW}/when2call/train/when2call_train_pref.jsonl")):
        r = json.loads(l); tl = [norm_tool(t) for t in r["tools"]]
        if any(t is None for t in tl): st["when2call_pref:drop_tool_definition_invalid"] += 1; continue
        def conv(c):
            t = re.fullmatch(r"<TOOLCALL>\s*(\[.*\])\s*</TOOLCALL>", c.strip(), re.S)
            if not t: return c.strip()
            calls = [dict(name=str(x["name"]).replace(" ", "_"), arguments=x["arguments"]) for x in json.loads(t.group(1))]
            if check_calls(calls, tl): raise ValueError
            from ody_chat import tool_call_text; return tool_call_text(calls)
        try: ch = conv(r["chosen_response"]["content"]); rj = conv(r["rejected_response"]["content"])
        except Exception: st["when2call_pref:drop_call_invalid"] += 1; continue
        if any(grams(m["content"]) & BENCH for m in r["messages"]): st["when2call_pref:drop_benchmark_overlap"] += 1; continue
        f.write(json.dumps(dict(id=f"w2c-pref-{k}", messages=r["messages"], tools=tl, chosen=ch, rejected=rj), ensure_ascii=False) + "\n"); np_ += 1
rep = dict(rows=dict(rows), tokens=dict(toks), calls=dict(ncalls), pairs_when2call=np_, stats=dict(sorted(st.items())))
json.dump(rep, open(f"{OUT}/MANIFEST.json", "w"), indent=1); print("TC_BUILD_DONE", json.dumps(rep)[:3000])
