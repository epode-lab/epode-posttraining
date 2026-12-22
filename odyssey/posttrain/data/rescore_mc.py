#!/usr/bin/env python3
"""rescore_mc.py RUN [RUN ...]: re-scores the saved multiple-choice replies of finished evaluations (CPU only) with the old and the new
letter extraction. Old: "answer is (X)", else the first "(X)", else the first standalone capital A-J (which can be the article "A" or the
pronoun "I" of a reasoning text). New: the LAST of "answer is ... X" / boxed X / "(X)" / "答案是 X", else the last standalone letter of the
last line. Shows how much of a score change is the extraction and how much is the model."""
import json, os, re, sys
sys.path[:0] = ["/data/pt/engine", "/data/pt/data", "/opt/posttrain_v1/code", "/data/posttrain_b300_backup/code", "/opt/flag_eval"]
for k, v in dict(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HOME="/opt/hf_home", HF_DATASETS_CACHE="/opt/posttrain_v1/hf_datasets", TOKENIZERS_PARALLELISM="false").items(): os.environ[k] = v
from pt_eval import OdyEval, letter_new
ev = OdyEval()


def old(a):
    m = re.search(r"answer is \(?([A-J])\)?", a) or re.search(r"\(([A-J])\)", a) or re.search(r"\b([A-J])\b", a); return m.group(1) if m else None


for run in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"/data/pt/runs/{run}/eval.samples.jsonl")]
    for task, gold in (("mmlu", ev.mmlu_gold), ("logiqa", ev.lq_gold)):
        rr = sorted((r for r in rows if r["task"] == task), key=lambda r: r["i"])
        if not rr: continue
        o = sum(old(r["reply"]) == gold[r["i"]] for r in rr); n = sum(letter_new(r["reply"]) == gold[r["i"]] for r in rr)
        none = sum(letter_new(r["reply"]) is None for r in rr); diff = sum(old(r["reply"]) != letter_new(r["reply"]) for r in rr)
        print(f"{run:34s} {task:7s} n={len(rr)} old {100 * o / len(rr):.2f} new {100 * n / len(rr):.2f} | extraction differs on {diff}, no letter (new) {none}")
