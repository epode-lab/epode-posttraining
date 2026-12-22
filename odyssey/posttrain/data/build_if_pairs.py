#!/usr/bin/env python3
"""build_if_pairs.py MINED.jsonl OUT.jsonl [MINED2.jsonl ...]: preference pairs from on-policy answers (pt_mine.py) on the constraint-prompt pool.
rejected = the model's own answer when it loops, does not stop, or breaks a constraint; chosen = the teacher answer for the same prompt that
passed the instruction checkers (ifsft_rows.jsonl). Prompts without a verified teacher answer are skipped. Prints counts per failure kind."""
import collections, json, sys
D = "/data/posttrain_b300_backup/data"
prompts = {}
for f in ("ifb_prompts.jsonl", "if_prompts.jsonl"):
    for l in open(f"{D}/{f}"):
        r = json.loads(l); prompts[r["id"]] = r["prompt"]
teacher = {}
for l in open(f"{D}/ifsft_rows.jsonl"):
    r = json.loads(l); teacher[r["id"]] = r["messages"][-1]["content"]
st = collections.Counter(); seen = set()
with open(sys.argv[2], "w") as f:
    for path in [sys.argv[1]] + sys.argv[3:]:
        for l in open(path):
            m = json.loads(l); st["mined"] += 1
            why = [k for k, bad in (("loop", m["loop"]), ("no_stop", not m["stop"]), ("constraint", m["follows"] is False)) if bad]
            if not why: st["good"] += 1; continue
            if m["id"] not in teacher: st["bad_without_teacher"] += 1; continue
            if m["id"] in seen or m["reply"].strip() == teacher[m["id"]].strip(): continue
            seen.add(m["id"]); st["pairs"] += 1; st["why:" + "+".join(why)] += 1
            f.write(json.dumps(dict(id=m["id"], prompt=prompts[m["id"]], chosen=teacher[m["id"]], rejected=m["reply"], why=why), ensure_ascii=False) + "\n")
print(json.dumps(dict(st)))
