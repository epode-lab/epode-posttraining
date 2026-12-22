#!/usr/bin/env python3
"""convert_public.py OUT_JSONL PREF_JSONL (A40, 2026-12-09): free public tool-use / human-chat data -> our message format
(system = intro + tool rule + one JSON tool definition per line; an assistant call turn = one <tool_call>{json}</tool_call> line per call;
tool outputs = <tool_result>...</tool_result> system messages). Licences: ToolACE Apache-2.0, When2Call
CC-BY-4.0, hermes-function-calling-v1 Apache-2.0, smoltalk apigen-80k Apache-2.0 (from xLAM, CC-BY-4.0), no_robots CC-BY-NC-4.0.
  toolace   : Team-ACE/ToolACE, python-style calls [F(a=1), G(b="x")] parsed with ast; final replies filtered (boilerplate, markdown)
  hermes    : NousResearch func-calling.json (multi-call, multi-turn, <tool_call>/<tool_response> blocks)
  apigen    : smoltalk apigen-80k: request -> the call turn only (no results in the source)
  w2c_ask   : When2Call SFT replies that ask for a missing argument; w2c_call: When2Call preference 'chosen' tool calls as SFT
  no_robots : HuggingFaceH4/no_robots, human-written replies (train split)
PREF_JSONL keeps When2Call preference pairs (chosen / rejected) in our format for the later preference stage."""
import ast, glob, json, random, re, sys
import pyarrow.parquet as pq
OUT, PREF = sys.argv[1:3]
H = "/opt/hf_home/hub"; rnd = random.Random(20261209)
INTROS = ["You are a helpful assistant with access to tools.", "You are a concise assistant that can call tools.",
          "You help people get things done. You can use tools.", "You are a friendly assistant. You can use tools when they help."]
RULE = ("To use tools, reply with only <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> lines. Tool results come back as "
        "<tool_result>...</tool_result>. Use a tool only when it is needed; otherwise answer directly.")
BOILER = re.compile(r"(?i)\b(as an ai|an ai (language )?model|language model|i hope this helps|great question|i'?d be (happy|glad) to|"
                    r"feel free to|let me know if you|in conclusion|delve|it'?s important to note|certainly!|absolutely!|happy to help)\b")


def sysmsg(tools):
    lines = [rnd.choice(INTROS), RULE, "Tools:"]
    for t in tools:
        t = t.get("function", t) if isinstance(t, dict) else t
        lines.append(json.dumps({k: t[k] for k in ("name", "description", "parameters") if k in t}, ensure_ascii=False))
    return {"role": "system", "content": "\n".join(lines)}


def call_line(name, args): return "<tool_call>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool_call>"


def reply_ok(c, cap=1500):
    return 0 < len(c) <= cap and not BOILER.search(c) and c.count("**") <= 8 and len(re.findall(r"(?m)^#{1,4} ", c)) <= 1


out, pref, stats = [], [], {}


def add(kind, msgs):
    out.append(dict(kind=kind, messages=msgs)); stats[kind] = stats.get(kind, 0) + 1


# ---- ToolACE
def py_calls(s):
    """[F(a=1), Some Tool Name(b="x")] -> [(name, args)]; tool names may contain spaces / dots / dashes (ToolACE), so every name
    is swapped for a placeholder before ast parsing and mapped back afterwards"""
    names = {}

    def ph(m):
        k = f"__T{len(names)}"; names[k] = m.group(2).strip(); return m.group(1) + k + "("
    s2 = re.sub(r"(^\s*\[\s*|,\s*)([A-Za-z][\w .\-/]*?)\(", ph, s.strip())
    try:
        node = ast.parse(s2, mode="eval").body
    except Exception:
        return None
    if not isinstance(node, ast.List): return None
    cs = []
    for e in node.elts:
        if not isinstance(e, ast.Call): return None
        name = names.get(ast.unparse(e.func), ast.unparse(e.func))
        try: args = {k.arg: ast.literal_eval(k.value) for k in e.keywords}
        except Exception: return None
        cs.append((name, args))
    return cs or None


T = json.load(open(glob.glob(f"{H}/datasets--Team-ACE--ToolACE/snapshots/*/data.json")[0])); rnd.shuffle(T)
for r in T:
    i = r["system"].find("[", r["system"].find("invoke:"))
    if i < 0: continue
    try: tools = json.JSONDecoder().raw_decode(r["system"][i:])[0]
    except Exception: continue
    msgs, good = [sysmsg(tools)], True
    for c in r["conversations"]:
        v = c["value"].strip()
        if c["from"] == "user": msgs.append({"role": "user", "content": v})
        elif c["from"] == "tool": msgs.append({"role": "system", "content": "<tool_result>" + v + "</tool_result>"})
        elif c["from"] == "assistant":
            if v.startswith("["):              # a call turn: parse it or drop the conversation (never keep it as text)
                cs = py_calls(v)
                if not cs: good = False; break
                msgs.append({"role": "assistant", "content": "\n".join(call_line(n, a) for n, a in cs)})
            elif reply_ok(v): msgs.append({"role": "assistant", "content": v})
            else: good = False; break
    if good and msgs[-1]["role"] == "assistant" and stats.get("toolace", 0) < 6000: add("toolace", msgs)

# ---- hermes func-calling
Hm = json.load(open(glob.glob(f"{H}/datasets--NousResearch--hermes-function-calling-v1/snapshots/*/func-calling.json")[0]))
for r in Hm:
    try: tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
    except Exception: continue
    msgs, good = [sysmsg(tools)], True
    for c in r["conversations"]:
        v = c["value"].strip()
        if c["from"] == "system": continue
        if c["from"] == "human": msgs.append({"role": "user", "content": v})
        elif c["from"] == "tool":
            for b in re.findall(r"<tool_response>\s*(.*?)\s*</tool_response>", v, re.S) or [v]:
                msgs.append({"role": "system", "content": "<tool_result>" + b.strip() + "</tool_result>"})
        elif c["from"] == "gpt":
            blocks = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", v, re.S)
            if blocks:
                try: cs = [json.loads(b) for b in blocks]
                except Exception: good = False; break
                msgs.append({"role": "assistant", "content": "\n".join(call_line(d["name"], d.get("arguments", {})) for d in cs)})
            elif reply_ok(v, 1800): msgs.append({"role": "assistant", "content": v})
            else: good = False; break
    if good and msgs[-1]["role"] == "assistant": add("hermes", msgs)

# ---- apigen (call turn only)
A = pq.read_table(glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data/apigen-80k/train-*.parquet")[0]).to_pylist(); rnd.shuffle(A)
for r in A:
    if stats.get("apigen", 0) >= 4000: break
    ms = r["messages"]; s = next((m["content"] for m in ms if m["role"] == "system"), "")
    m = re.search(r"(\[\s*\{.*\}\s*\])", s, re.S)
    try: tools = json.loads(m.group(1)) if m else None
    except Exception: tools = None
    u = next((m["content"] for m in ms if m["role"] == "user"), None); a = ms[-1]["content"] if ms[-1]["role"] == "assistant" else ""
    cm = re.match(r"\s*<tool_call>\s*(\[.*\])\s*</tool_call>\s*$", a, re.S)
    if not (tools and u and cm): continue
    try: cs = json.loads(cm.group(1))
    except Exception: continue
    add("apigen", [sysmsg(tools), {"role": "user", "content": u}, {"role": "assistant", "content": "\n".join(call_line(d["name"], d.get("arguments", {})) for d in cs)}])

# ---- When2Call
def w2c_tools(ts): return [json.loads(t) if isinstance(t, str) else t for t in ts]


W = [json.loads(l) for l in open(glob.glob(f"{H}/datasets--nvidia--When2Call/snapshots/*/train/when2call_train_sft.jsonl")[0])]; rnd.shuffle(W)
for r in W:
    a = r["messages"][-1]["content"].strip()
    if r["tools"] and a.endswith("?") and stats.get("w2c_ask", 0) < 2500 and not a.lower().startswith("apolog"):
        add("w2c_ask", [sysmsg(w2c_tools(r["tools"]))] + r["messages"])
WP = [json.loads(l) for l in open(glob.glob(f"{H}/datasets--nvidia--When2Call/snapshots/*/train/when2call_train_pref.jsonl")[0])]
for r in WP:
    ch, rj = r["chosen_response"]["content"].strip(), r["rejected_response"]["content"].strip()
    base = [sysmsg(w2c_tools(r["tools"]))] + r["messages"]

    def conv(x):
        mm = re.match(r"\s*<TOOLCALL>\s*(\[.*\])\s*</TOOLCALL>\s*$", x, re.S)
        if not mm: return x
        try: return "\n".join(call_line(d["name"], d.get("arguments", {})) for d in json.loads(mm.group(1)))
        except Exception: return None
    c2, r2 = conv(ch), conv(rj)
    if c2 is None or r2 is None: continue
    pref.append(dict(kind="w2c_pref", prompt=base, chosen=c2, rejected=r2))
    if "<tool_call>" in c2 and stats.get("w2c_call", 0) < 3000: add("w2c_call", base + [{"role": "assistant", "content": c2}])

# ---- no_robots
NR = pq.read_table(glob.glob(f"{H}/datasets--HuggingFaceH4--no_robots/snapshots/*/data/train-*.parquet")[0]).to_pylist()
for r in NR:
    ms = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
    if ms[-1]["role"] != "assistant": continue
    if all(reply_ok(m["content"], 2200) for m in ms if m["role"] == "assistant"): add("no_robots", ms)

with open(OUT, "w") as f:
    for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
with open(PREF, "w") as f:
    for x in pref: f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("PUBLIC", json.dumps(stats), "| pref pairs", len(pref), flush=True)
