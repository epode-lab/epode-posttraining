#!/usr/bin/env python3
"""pt_tools_eval.py: function-calling evaluation for the fast suite (task "bfcl").

Berkeley Function-Calling Leaderboard v3, the single-turn categories with abstract-syntax-tree answers: simple (400: one function, one call),
multiple (200: pick the right function of several), parallel (200: several calls of one function), parallel_multiple (200), and irrelevance
(240: no listed function fits, the right behaviour is NOT to call). Prompts use the model's own tool layout (data/ody_chat.py render_tools =
compat/chat_template.jinja): the functions go into the system block, the model answers with <tool_call> blocks.
Scoring follows the leaderboard's AST checker: every expected call must be matched by a distinct emitted call with the same function name,
every required parameter present, every given value in the list of accepted values (strings compared after removing case, spaces and the
punctuation , . / - _ * ^; 5 == 5.0), and no parameter that is not listed. A reply with a malformed <tool_call> block is wrong.
Reported: bfcl = mean of the four call categories, bfcl_irrelevance, each category, bfcl_valid = share of replies in the call categories
whose calls are well-formed JSON naming a listed function with schema-valid arguments."""
import json, os, re
from ody_chat import parse_tool_calls

ROOT = "/data/pt/tools/raw/bfcl"; CALL_CATS = ("simple", "multiple", "parallel", "parallel_multiple"); TYPE = {"dict": "object", "float": "number", "bool": "boolean", "str": "string",
        "int": "integer", "list": "array", "tuple": "array", "double": "number", "long": "integer", "String": "string", "Boolean": "boolean", "char": "string", "byte": "integer", "short": "integer",
        "ArrayList": "array", "HashMap": "object", "Array": "array", "any": None}


def norm_schema(s):
    if isinstance(s, list): return [norm_schema(x) for x in s]
    if not isinstance(s, dict): return s
    o = {}
    for k, v in s.items():
        if k == "type" and isinstance(v, str):
            v = TYPE.get(v, v)
            if v is None: continue
        elif k == "properties" and isinstance(v, dict): v = {a: norm_schema(b) for a, b in v.items()}
        elif k in ("items", "additionalProperties"): v = norm_schema(v)
        o[k] = v
    return o


def _std(x):
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", x).lower().replace("'", '"')


def _match(v, a):
    if isinstance(a, bool) or isinstance(v, bool): return isinstance(v, bool) and isinstance(a, bool) and v == a
    if isinstance(a, str) and isinstance(v, str): return _std(v) == _std(a)
    if isinstance(a, (int, float)) and isinstance(v, (int, float)): return float(v) == float(a)
    if isinstance(a, (list, tuple)) and isinstance(v, (list, tuple)): return len(a) == len(v) and all(_match(x, y) for x, y in zip(v, a))
    if isinstance(a, dict) and isinstance(v, dict):                    # nested object: every value has its own list of accepted values
        for k, acc in a.items():
            acc = acc if isinstance(acc, list) else [acc]
            if k not in v:
                if "" not in acc: return False
            elif not any(_match(v[k], x) for x in acc if x != ""): return False
        return all(k in a for k in v)
    return v == a


def call_ok(call, gt):
    (name, params), = gt.items()
    if call["name"] != name: return False
    args = call["arguments"]
    for p, acc in params.items():
        if p not in args:
            if "" not in acc: return False                              # "" in the accepted list marks an optional parameter
        elif not any(_match(args[p], x) for x in acc if x != "") and not (args[p] == "" and "" in acc): return False
    return all(p in params for p in args)


def calls_ok(calls, gts):
    if calls is None or len(calls) != len(gts): return False
    left = list(calls)
    for gt in gts:
        k = next((i for i, c in enumerate(left) if call_ok(c, gt)), None)
        if k is None: return False
        left.pop(k)
    return True


class BFCL:
    def __init__(s, R, root=ROOT):
        s.items = []
        for cat in CALL_CATS + ("irrelevance",):
            ans = {}
            if cat != "irrelevance": ans = {a["id"]: a["ground_truth"] for a in (json.loads(l) for l in open(f"{root}/possible_answer/BFCL_v3_{cat}.json"))}
            for l in open(f"{root}/BFCL_v3_{cat}.json"):
                r = json.loads(l)
                tools = [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""), "parameters": norm_schema(f.get("parameters") or {"type": "object", "properties": {}})}} for f in r["function"]]
                s.items.append(dict(cat=cat, id=r["id"], tools=tools, messages=r["question"][0], gt=ans.get(r["id"])))
        s._prompts = [R.prompt_tools(x["messages"], x["tools"]) for x in s.items]

    def prompts(s): return s._prompts

    def score(s, replies):
        import jsonschema
        ok = {}; n = {}; valid = nv = 0; rec = []
        for x, t in zip(s.items, replies):
            _, calls = parse_tool_calls(t); c = x["cat"]; n[c] = n.get(c, 0) + 1
            if c == "irrelevance": good = calls == []
            else:
                good = calls_ok(calls, x["gt"]); nv += 1; by = {tl["function"]["name"]: tl["function"]["parameters"] for tl in x["tools"]}; v = bool(calls)
                for cl in calls or []:
                    try:
                        if cl["name"] not in by: raise ValueError
                        jsonschema.Draft7Validator(by[cl["name"]]).validate(cl["arguments"])
                    except Exception: v = False
                valid += v
            ok[c] = ok.get(c, 0) + good; rec.append(dict(id=x["id"], cat=c, ok=bool(good), reply=t))
        res = {f"bfcl_{c}": round(100 * ok.get(c, 0) / n[c], 2) for c in n}
        res["bfcl"] = round(sum(res[f"bfcl_{c}"] for c in CALL_CATS) / len(CALL_CATS), 2); res["bfcl_valid"] = round(100 * valid / max(1, nv), 2)
        return res, rec
