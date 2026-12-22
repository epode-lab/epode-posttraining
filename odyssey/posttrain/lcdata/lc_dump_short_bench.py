#!/usr/bin/env python3
"""lc_dump_short_bench.py OUT_DIR: every short benchmark item we evaluate on, one {"text": ...} per line in OUT_DIR/<set>.jsonl, as class 0
of the long-context 13-gram index (lc_decon_build_index.py --ev2 OUT_DIR). Sets: the list of posttrain_v1/code/decontam.py (GSM8K, MATH,
GSM-Plus, HumanEval, MBPP, IFEval, MMLU, MMLU-Pro, C-Eval, CMMLU, ARC, BoolQ, OpenBookQA, SciQ, HellaSwag, WinoGrande, PIQA) plus LogiQA,
IFBench and Multi-IF from their local copies. Prints counts only; a set that cannot be loaded is reported and skipped."""
import csv, glob, json, os, sys
sys.path.insert(0, "/opt/posttrain_v1/code")
from decontam import EVAL_SETS
from datasets import load_dataset, get_dataset_config_names
out = sys.argv[1]; os.makedirs(out, exist_ok=True); rep = {}


def write(name, texts):
    texts = [t for t in texts if isinstance(t, str) and len(t) >= 20]
    with open(f"{out}/{name}.jsonl.tmp", "w") as f:
        for t in texts: f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    os.replace(f"{out}/{name}.jsonl.tmp", f"{out}/{name}.jsonl"); rep[name] = len(texts); print(name, len(texts), flush=True)


for name, repo, cfgs, splits, fn in EVAL_SETS:
    if os.path.exists(f"{out}/{name}.jsonl"): continue
    texts = []
    try:
        for c in (get_dataset_config_names(repo) if cfgs == "ALL" else (cfgs or [None])):
            for sp in splits:
                try: texts += [fn(r) for r in load_dataset(repo, c, split=sp)]
                except Exception as e: print(name, c, sp, "skipped:", repr(e)[:120], flush=True)
    except Exception as e: print(name, "FAILED", repr(e)[:200], flush=True)
    if texts: write(name, texts)
try:
    ds = load_dataset("EleutherAI/logiqa", split="test"); write("logiqa", [r["context"] + "\n" + r["question"] + "\n" + "\n".join(r["options"]) for r in ds])
except Exception as e: print("logiqa FAILED", repr(e)[:200])
for p in glob.glob("/data/pt/ext/IFBench/data/*.jsonl"):
    write("ifbench_" + os.path.basename(p)[:-6], [json.loads(l).get("prompt", "") for l in open(p)])
for p in glob.glob("/data/pt/ext/**/multiIF*.csv", recursive=True):
    rows = list(csv.DictReader(open(p))); write("multi_if", [r.get(f"turn_{k}_prompt", "") for r in rows for k in (1, 2, 3)])
json.dump(rep, open(f"{out}/REPORT.json", "w"), indent=1); print("SHORT_DUMP_DONE", sum(rep.values()))
