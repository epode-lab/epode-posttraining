#!/usr/bin/env python3
"""build_ds.py OUT CHAT_FRAC DS_JSONL... (2026-12-18): SFT set for the self-distilled thinking model.
Rows from distill_base.py (the base model's own correct reasoning, think + answer), at most 2 per question across files, plus
conversations from the pretraining chat chunks with an empty think block (CHAT_FRAC of the distilled tokens) so plain chat stays.
Format: <|eot|><|user|>\nQ<|assistant|>\n<|think|>\nTHINK\n<|/think|>\nANSWER<|reserved_0|>; only the assistant part is trained."""
import collections, json, random, sys
from tokenizers import Tokenizer
OUT, CF, FILES = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); random.seed(4)
def enc(s): return tok.encode(s, add_special_tokens=False).ids
import os
TEXT_TAGS = os.environ.get("TAGS") == "text"
def row(turns, src):
    ids, mask = [0], [0]
    for u, th, a in turns:
        if TEXT_TAGS:      # plain-text tags made of ordinary trained tokens; "<think>\n" belongs to the prompt
            p = [4] + enc("\n" + u.strip()) + [5] + enc("\n<think>\n"); ids += p; mask += [0] * len(p)
            b = enc((th.strip() + "\n" if th else "") + "</think>\n\n" + a.strip()) + [9]; ids += b; mask += [1] * len(b)
            continue
        p = [4] + enc("\n" + u.strip()) + [5] + enc("\n"); ids += p; mask += [0] * len(p)
        b = [7] + enc("\n" + (th.strip() + "\n" if th else "")) + [8] + enc("\n" + a.strip()) + [9]; ids += b; mask += [1] * len(b)
    return {"ids": ids, "mask": mask, "src": src}
import re
per_q, rows = collections.defaultdict(set), []
drop = 0
for f in FILES:
    for l in open(f):
        x = json.loads(l); k = " ".join(x["think"].split())
        # a think block must end with a finished sentence / formula (not "... the final answer is")
        if x["src"] in ("ds_math", "ds_gsm8k") and not re.search(r"[.!?)\]$}]\s*$", x["think"].strip()): drop += 1; continue
        # one answer format for every maths item: GSM answers boxed like MATH
        m = re.match(r"The answer is (.+?)\.?$", x["answer"].strip())
        if x["src"] in ("ds_gsm8k", "rs_gsm8k") and m: x["answer"] = f"The final answer is $\\boxed{{{m.group(1)}}}$."
        # multiple-choice thinking was cut at "answer is": drop a dangling "The" / "So the" / "Therefore, the" at its end
        x["think"] = re.sub(r"[\s,]*\b(?:(?:So|Thus|Therefore|Hence),?\s+)?(?:the|The)\s*$", "", x["think"].strip()).strip()
        k = " ".join(x["think"].split())
        if len(per_q[x["q"]]) >= 2 or k in per_q[x["q"]]: continue
        per_q[x["q"]].add(k); rows.append(row([(x["q"], x["think"], x["answer"])], x["src"]))
dtok = sum(len(r["ids"]) for r in rows); budget = CF * dtok; used = 0
cr = [json.loads(l) for l in open("/opt/think/data/chat_rows.jsonl")]; random.shuffle(cr)
for c in cr:
    if used >= budget: break
    t = c["turns"]; r = row([(t[i][1], None, t[i + 1][1]) for i in range(0, len(t) - 1, 2)], "chat"); used += len(r["ids"]); rows.append(r)
rows = [r for r in rows if len(r["ids"]) <= 4096]; random.shuffle(rows)
rep = collections.Counter()
with open(OUT, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n"); rep[r["src"] + " rows"] += 1; rep[r["src"] + " tok"] += len(r["ids"])
for k in sorted(rep): print("REPORT", k, rep[k])
print("dropped unfinished think endings:", drop)
print("TOTAL rows", len(rows), "tokens", sum(len(r["ids"]) for r in rows))
