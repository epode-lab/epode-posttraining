#!/usr/bin/env python3
"""prep_r6.py (RTX PRO 6000, 2026-12-18 16:45 UTC): inputs for the revised r6 after r5's LogiQA regression (27.04 vs r4 33.49:
16% of answers looped until the token limit; finished answers no better than the base). r5 saw only long teacher traces on logic
(the base's own logic self-distillation gave 0 rows), i.e. pure long CoT, which small models fail to learn (Mix Distillation,
arXiv 2502.12143, keeps long CoT to about 20%). 68% of the teacher traces also end in "drafting / output generation / final check"
text that r5 copied. Writes:
  data/teacher_short_r6.jsonl  teacher rows, think cut at the first drafting/meta line (only when it starts after 30% of the
                               think), "Here's a thinking process:" header removed, then kept if <= 1,000 tokens (logic / commonsense)
                               or <= 1,200 tokens (maths)
  data/rft_r5_clean.jsonl      r5's shortest correct solutions without looping (no line of > 30 chars repeated)
  data/code_replay.jsonl       the base's own verified code rows (ds_mbpp, ds_synth_fn) that r5 was trained on"""
import json, re, collections
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); n = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
META = re.compile(r"(?im)^\s*[\[\(*#0-9.\s]*\s*(Output Generation|Final Check|Self-Correction|Output matches|Proceeds|Done\.|Final Output|"
                  r"Drafting the response|Constructing the (final )?(response|answer)|Let.?s draft|Final answer formulation|Formatting)\b.*$")
LOGIC = {"t_logiqa", "t_logiqa2", "t_reclor", "t_folio", "t_csqa"}
st = collections.Counter()
def looping(t):
    L = [l.strip() for l in t.split("\n") if len(l.strip()) > 30]; return len(L) != len(set(L))
with open("/opt/think/data/teacher_short_r6.jsonl", "w") as f:
    for l in open("/opt/teacher/teacher.jsonl"):
        r = json.loads(l); t = r["think"]; m = META.search(t)
        if m and m.start() > 0.3 * len(t): t = t[:m.start()]; st["meta cut"] += 1
        t = re.sub(r"^\s*Here'?s a thinking process:?\s*\n", "", t).rstrip()
        if not re.search(r"[.!?)\]$}*`]\s*$", t): st["drop unfinished after cut"] += 1; continue
        k = n(t); cap = 1000 if r["src"] in LOGIC else 1200
        if k > cap: st[r["src"] + " too long"] += 1; continue
        if looping(t): st["drop teacher loop"] += 1; continue
        r["think"] = t; r["teacher_tokens"] = k; f.write(json.dumps(r, ensure_ascii=False) + "\n"); st[r["src"] + " kept"] += 1
with open("/opt/think/data/rft_r5_clean.jsonl", "w") as f:
    for l in open("/opt/think/data/rft_r5.jsonl"):
        r = json.loads(l)
        if looping(r["think"]): st["rft loop dropped"] += 1; continue
        f.write(l); st["rft " + r["src"] + " kept"] += 1
with open("/opt/think/data/code_replay.jsonl", "w") as f:
    for p in ("/opt/think/data/ds_base.jsonl", "/opt/think/data/ds_base_part0.jsonl"):
        for l in open(p):
            if json.loads(l)["src"] in ("ds_mbpp", "ds_synth_fn"): f.write(l); st["code replay"] += 1
for k in sorted(st): print(k, st[k])
