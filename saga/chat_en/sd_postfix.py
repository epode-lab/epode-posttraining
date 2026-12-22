#!/usr/bin/env python3
"""sd_postfix.py WORK_DIR OUT_JSONL (A40, 2026-12-09): final self-distilled set for v3c from sd_all.jsonl + the checks in WORK_DIR.
  sd_tulu_if     kept only with a reply that passes lm-eval's IFEval checker on the Qwen-extracted spec (greedy, else a resampled
                 candidate: if_greedy.jsonl, if_resampled.jsonl); prompts with no checkable constraint -> Qwen judge (judge_*.jsonl)
  sd_constraints kept only when the Qwen judge passes the greedy reply, else the first resampled candidate it passes
  knowledge kinds (magpie, no_robots, systemchats, oasst2, everyday, notool): Qwen fact check (fact_*.jsonl)
                 ok -> keep; fixed -> keep the corrected reply when the edit is small (difflib ratio >= 0.75 and length within
                 +-30%), else drop; "fixed" with an unchanged text -> drop; drop -> drop; unparsed -> keep (base model's own reply)
  sd_gsm8k, rewrite, summarize: unchanged (gsm8k already answer-checked; rewrite / summarize are grounded in the given text)
Writes OUT_JSONL in sd_all.jsonl's format and prints the counts."""
import collections, difflib, glob, json, os, sys
W, OUT = sys.argv[1:3]
KNOW = {"sd_magpie", "sd_pub_no_robots", "sd_systemchats", "sd_oasst2", "sd_everyday", "sd_notool"}


def load(pattern, key="id"):
    d = {}
    for f in sorted(glob.glob(os.path.join(W, pattern))):
        for l in open(f):
            try: r = json.loads(l); d[r[key]] = r
            except Exception: pass
    return d


SD = [json.loads(l) for l in open(os.path.join(W, "sd_indexed.jsonl"))]
ifg, ifr = load("if_greedy.jsonl"), load("if_resampled.jsonl")
jg, jr = load("judge_greedy_out_*.jsonl"), load("judge_resampled_out_*.jsonl")
fact = load("fact_out_*.jsonl"); st = collections.Counter(); fixes = []
with open(OUT, "w") as f:
    for x in SD:
        k, i = x["kind"], x["id"]; reply = None
        if k == "sd_tulu_if":
            g = ifg.get(i, {})
            if g.get("status") == "pass": reply = g["reply"]; st["if_pass_greedy"] += 1
            elif g.get("status") == "fail" and ifr.get(i, {}).get("status") == "pass": reply = ifr[i]["reply"]; st["if_pass_resampled"] += 1
            elif g.get("status") == "unchecked" and jg.get(i, {}).get("pass"): reply = x["reply"]; st["if_unchecked_judge_pass"] += 1
            else: st["if_drop"] += 1
        elif k == "sd_constraints":
            if jg.get(i, {}).get("pass"): reply = x["reply"]; st["cons_pass_greedy"] += 1
            else:
                c = [jr[j]["reply"] for j in sorted(jr) if j.startswith(i + "#") and jr[j].get("pass")]
                if c: reply = c[0]; st["cons_pass_resampled"] += 1
                else: st["cons_drop"] += 1
        elif k in KNOW:
            v = fact.get(i, {}); vd = v.get("verdict")
            if vd == "drop": st["fact_drop"] += 1
            elif vd == "fixed" and isinstance(v.get("fixed"), str) and v["fixed"].strip():
                new = v["fixed"].strip(); r = difflib.SequenceMatcher(None, x["reply"], new).ratio(); lr = len(new) / max(1, len(x["reply"]))
                if r >= 0.995: st["fact_fix_unchanged_drop"] += 1          # "fixed" but the text kept the error (seen in the Qwen test)
                elif r >= 0.75 and 0.7 <= lr <= 1.3: reply = new; st["fact_fixed"] += 1; fixes.append(dict(id=i, errors=v.get("errors"), ratio=round(r, 3)))
                else: st["fact_fix_too_big_drop"] += 1
            else: reply = x["reply"]; st["fact_ok" if vd == "ok" else "fact_unparsed_keep"] += 1
        else:
            reply = x["reply"]; st["keep_" + k] += 1
        if reply:
            f.write(json.dumps(dict(kind=k, messages=x["prompt"] + [dict(role="assistant", content=reply)], how=x.get("how")), ensure_ascii=False) + "\n")
json.dump(fixes, open(os.path.join(W, "fact_fixes.json"), "w"), ensure_ascii=False, indent=0)
print("SD_POSTFIX", json.dumps(dict(st)), flush=True)
