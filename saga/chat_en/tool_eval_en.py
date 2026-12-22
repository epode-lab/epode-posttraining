#!/usr/bin/env python3
"""tool_eval_en.py CKPT HELDOUT_JSON OUT_JSON (A40, 2026-12-09): agent-loop evaluation of tool use on held-out tasks built by
build_chat_en_v2.py from validation / test splits (GSM8K test, SQuAD v2 validation, HotpotQA validation, synthetic weather / units /
time / actions with another seed, everyday-conversations test for no-tool cases).
Loop: prompt = system (tool list) + first user turn; generate greedily (stop END / EOT / <|user|>); a reply that is exactly one
<tool_call> is executed — calculator really evaluates the expression, every other tool returns the reference result of that task when
the tool name is the expected one (else an error result) — and generation continues, up to 8 calls; the first non-call reply is final.
Scores per kind: right first action (expected tool, or no call for notool), valid call format, task success (final answer contains the
reference value / answer span; GSM8K: last number = gold), calls per task, final reply length, boilerplate rate."""
import json, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model"); sys.path.insert(0, "/opt/tmp/chat_en")
from flag_eval_build import build
from tokenizers import Tokenizer
from tools_common import parse_call, safe_eval, fmt_num, result
ck, held, out = sys.argv[1:4]
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
NL = enc("\n"); ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}
BOILER = re.compile(r"(?i)\b(as an ai|language model|i hope this helps|great question|i'?d be (happy|glad) to|feel free to|let me know if you|certainly!|absolutely!)")
m = build(ck, "/opt/flag_eval/saga_kf7b65.json"); t0 = time.time()


def parse_calls(reply):
    """all lines must be well-formed calls -> list of (name, args); else None (plain reply or malformed)"""
    lines = [l for l in (reply or "").strip().split("\n") if l.strip()]
    if not lines or not all("<tool_call>" in l for l in lines): return None
    cs = [parse_call(l) for l in lines]
    return cs if all(cs) else None
TASKS = json.load(open(held))


def prompt_ids(msgs):
    ids = [EOT]
    for x in msgs: ids += [ROLE[x["role"]]] + enc("\n" + x["content"].strip()) + [END] + NL
    return ids + [ASSIST] + NL


@torch.no_grad()
def gen(prompts, n_new=384, bs=24):
    outs = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; P = [prompts[i] for i in idx]; L = max(len(x) for x in P)
        ids = torch.tensor([[0] * (L - len(x)) + x for x in P], device="cuda")
        am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in P], device="cuda")
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=n_new, do_sample=False, eos_token_id=[EOT, END, USER], pad_token_id=0)
        for j, i in enumerate(idx):
            g = o[j, L:].tolist(); k = next((k for k, t in enumerate(g) if t in (EOT, END, USER)), None)
            outs[i] = (tok.decode(g[:k] if k is not None else g).strip(), k is not None)
    return outs


def ref_info(t):
    """expected tool, reference tool results (in order and per tool name), reference final answer"""
    ms = t["messages"]; calls, byname, pend = [], {}, []
    for x in ms:
        if x["role"] == "assistant":
            cs = parse_calls(x["content"]) or []
            calls += cs; pend += [c[0] for c in cs]
        elif x["role"] == "system" and x["content"].startswith("<tool_result>") and pend:
            byname.setdefault(pend.pop(0), []).append(x["content"])
    res = [x["content"] for x in ms if x["role"] == "system" and x["content"].startswith("<tool_result>")]
    first_user = next(i for i, x in enumerate(ms) if x["role"] == "user")
    # final answer of the FIRST user turn = first non-call assistant reply after it
    fin = next((x["content"] for x in ms[first_user + 1:] if x["role"] == "assistant" and not parse_call(x["content"])), "")
    nxt = next((x for x in ms[first_user + 1:] if x["role"] == "assistant"), None)
    first_names = sorted(c[0] for c in (parse_calls(nxt["content"]) or [])) if nxt else []
    return dict(tool=calls[0][0] if calls else None, results=res, byname=byname, first_names=first_names, final=fin,
                prompt=ms[:first_user + 1], calls=calls)


state = []
for t in TASKS:
    r = ref_info(t)
    if t["kind"] == "action" and r["tool"] is None: continue
    if not r["prompt"] or r["prompt"][-1]["role"] != "user": continue
    state.append(dict(kind=t["kind"], ref=r, msgs=list(r["prompt"]), trace=[], done=False, final=None, ncalls=0, bad_format=0, ri=0,
                      used={}))
for it in range(9):
    act = [s for s in state if not s["done"]]
    if not act: break
    res = gen([prompt_ids(s["msgs"]) for s in act])
    for s, (rep, stopped) in zip(act, res):
        cs = parse_calls(rep)
        if "<tool_call>" in rep and cs is None: s["bad_format"] += 1
        if cs is None or it == 8:
            s["final"] = rep; s["done"] = True; s["trace"].append(("reply", rep)); continue
        s["ncalls"] += len(cs); s["trace"].append(("call", rep)); s["msgs"].append({"role": "assistant", "content": rep})
        for name, args in cs:
            if name == "calculator" and "expression" in args:
                try: tr = result(fmt_num(safe_eval(str(args.get("expression", "")))))
                except Exception as e: tr = result("error: " + str(e)[:60])
            elif s["ref"]["byname"].get(name):
                q = s["ref"]["byname"][name]; i = s["used"].get(name, 0); tr = q[min(i, len(q) - 1)]; s["used"][name] = i + 1
            else:
                tr = result("error: no result")
            s["msgs"].append({"role": "system", "content": tr}); s["trace"].append(("result", tr))
    print("round", it, "active", len(act), round(time.time() - t0), "s", flush=True)

norm = lambda x: re.sub(r"[^a-z0-9.]", "", x.lower())
NOT = re.compile(r"(?i)(doesn'?t|does not|couldn'?t|could not|not (mention|say|found|in the)|no information|don'?t have)")


def success(s):
    k, r, f = s["kind"], s["ref"], s["final"] or ""
    if k == "notool": return s["ncalls"] == 0
    if k == "ds_tools": return s["right_first"]          # final-answer quality of the DeepSeek-held-out set is judged separately
    if k == "calc_gsm8k":
        gold = re.sub(r"<[^>]+>", "", r["results"][-1]) if r["results"] else ""
        nums = re.findall(r"-?\d[\d,]*\.?\d*", f); return bool(nums) and norm(nums[-1]).rstrip(".") == norm(gold).rstrip(".")
    if k in ("search_squad", "search_hotpot"):
        g = r["final"]
        if NOT.search(g): return bool(NOT.search(f))
        return norm(g.rstrip(".")) in norm(f) if g else False
    if k == "calc_direct":
        v = re.sub(r"<[^>]+>", "", r["results"][0]) if r["results"] else "x"; return norm(v) in norm(f.replace(",", ""))
    if k == "weather":
        o = json.loads(re.sub(r"</?tool_result>", "", r["results"][0])); return str(o["temp_c"]) in f or str(o["temp_f"]) in f
    if k == "units":
        o = json.loads(re.sub(r"</?tool_result>", "", r["results"][0])); return fmt_num(o["value"]) in f.replace(",", "")
    if k == "time":
        o = json.loads(re.sub(r"</?tool_result>", "", r["results"][0])); return o["local_time"] in f
    if k == "action":
        calls = [parse_call(x[1]) for x in s["trace"] if x[0] == "call"]
        return any(c and c[0] == r["tool"] and all(str(v).lower() in json.dumps(c[1]).lower() for kk, v in r["calls"][0][1].items() if kk in ("to", "time"))
                   for c in calls)
    return False


agg = {}
for s in state:
    first = next((x for x in s["trace"]), ("reply", ""))
    fc = parse_calls(first[1]) if first[0] == "call" else None
    if s["kind"] == "ds_tools": right = sorted(c[0] for c in (fc or [])) == s["ref"]["first_names"]
    elif s["kind"] == "notool": right = fc is None
    else: right = fc is not None and fc[0][0] == s["ref"]["tool"]
    s["right_first"] = right; s["success"] = success(s)
    a = agg.setdefault(s["kind"], dict(n=0, right_tool=0, success=0, calls=0, bad_format=0, chars=0, boiler=0))
    a["n"] += 1; a["right_tool"] += right; a["success"] += s["success"]; a["calls"] += s["ncalls"]; a["bad_format"] += s["bad_format"] > 0
    a["chars"] += len(s["final"] or ""); a["boiler"] += bool(BOILER.search(s["final"] or ""))
SC = {k: dict(n=a["n"], right_tool=round(100 * a["right_tool"] / a["n"], 1), success=round(100 * a["success"] / a["n"], 1),
              calls=round(a["calls"] / a["n"], 2), bad_format=round(100 * a["bad_format"] / a["n"], 1), final_chars=round(a["chars"] / a["n"]),
              boilerplate=round(100 * a["boiler"] / a["n"], 1)) for k, a in sorted(agg.items())}
N = sum(a["n"] for a in agg.values())
SC["ALL"] = dict(n=N, right_tool=round(100 * sum(a["right_tool"] for a in agg.values()) / N, 1), success=round(100 * sum(a["success"] for a in agg.values()) / N, 1))
json.dump(dict(ckpt=ck, scores=SC, items=[dict(kind=s["kind"], prompt=s["ref"]["prompt"][-1]["content"], system=s["ref"]["prompt"][0]["content"],
                                                trace=s["trace"], right_first=s["right_first"], success=s["success"], ref_final=s["ref"]["final"],
                                                final=s["final"]) for s in state], seconds=round(time.time() - t0)), open(out, "w"), ensure_ascii=False, indent=1)
for k, v in SC.items(): print("TOOL", k, json.dumps(v), flush=True)
