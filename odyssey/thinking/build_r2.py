#!/usr/bin/env python3
"""build_r2.py SFT_R1 RS_JSONL OUT [OP_KEEP] (2026-12-18): round-2 SFT set for the Odyssey thinking model.
Keeps from round 1: every human-rationale row (hu_*), the code rows (op_mbpp, op_synth_fn), the chat rows, and a fraction OP_KEEP
(default 0.5) of the earlier on-policy maths rows; adds every row of the round-1 model's own verified thinking (rs_*), rendered in
the same format. Shuffled; prints a per-source report."""
import collections, json, random, sys
from tokenizers import Tokenizer
SFT, RS, OUT = sys.argv[1:4]; KEEP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); random.seed(2)
def enc(s): return tok.encode(s, add_special_tokens=False).ids
rows, rep = [], collections.Counter()
for l in open(SFT):
    r = json.loads(l); s = r["src"]
    if s.startswith("hu_") or s in ("op_mbpp", "op_synth_fn", "chat") or random.random() < KEEP: rows.append(r)
import re
def consistent(x):
    """Multiple-choice self-samples: the chosen option must be supported by the reasoning (its numbers, or its words for CSQA),
    so lucky guesses with unrelated reasoning are dropped. Maths / GSM answers are verified exactly upstream."""
    if x["src"] not in ("rs_aqua", "rs_mathqa", "rs_csqa"): return True
    m = re.search(r"answer is \([A-J]\)\s*(.*?)\.?$", x["answer"].strip(), re.S)
    if not m or not m.group(1).strip(): return False
    opt, th = m.group(1).strip().lower(), x["think"].lower().replace(",", "")
    nums = re.findall(r"\d+(?:\.\d+)?", opt.replace(",", ""))
    if x["src"] != "rs_csqa" and nums: return all(n in th for n in nums)
    return opt in th
drop = 0
for l in open(RS):
    x = json.loads(l)
    if not consistent(x): drop += 1; continue
    p = [0, 4] + enc("\n" + x["q"].strip()) + [5] + enc("\n")
    b = [7] + enc("\n" + x["think"].strip() + "\n") + [8] + enc("\n" + x["answer"].strip()) + [9]
    rows.append({"ids": p + b, "mask": [0] * len(p) + [1] * len(b), "src": x["src"]})
rows = [r for r in rows if len(r["ids"]) <= 4096]; random.shuffle(rows)
with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n"); rep[r["src"] + " rows"] += 1; rep[r["src"] + " tok"] += len(r["ids"])
for k in sorted(rep): print("REPORT", k, rep[k])
print("dropped inconsistent multiple-choice self-samples:", drop)
print("TOTAL rows", len(rows), "tokens", sum(len(r["ids"]) for r in rows))
