#!/usr/bin/env python3
"""Stage-2 capability-distillation mix per model (plan section III shares, by assistant loss tokens).
usage: select_stage2.py MODEL(note|verse|canto) TOTAL_LOSS_TOKENS OUT_DIR
Teacher-distilled conversations (verified) fill up to TEACHER_FRAC of each class; the rest are original answers
with teacher-tag quality >= 4 (math: source answer checked against reference; code: execution-filtered sources first)."""
import json, random, sys
from collections import Counter
import pandas as pd

D = "/opt/epode_data2"
SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
VAL = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.val.jsonl"
SHARES = {
    "note": {"chat": .25, "instruction": .25, "reading": .18, "knowledge": .12, "math": .07, "logic": .06, "code": .04, "safety": .03},
    "verse": {"chat": .25, "instruction": .22, "reading": .15, "knowledge": .14, "math": .09, "logic": .07, "code": .05, "safety": .03},
    "canto": {"chat": .22, "instruction": .20, "reading": .13, "knowledge": .15, "math": .12, "logic": .08, "code": .07, "safety": .03},
}
TEACHER_FRAC = 0.6
EST = lambda s: len(s) / (1.4 if sum('一' <= ch <= '鿿' for ch in s[:400]) > 100 else 3.6)  # rough native tokens


def main():
    model, total, outdir = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    sh = SHARES[model]
    rng = random.Random(20261126)
    import glob
    teach = {}
    for fn in sorted(glob.glob(f"{D}/distill*_teacher.jsonl")):
        for l in open(fn):
            r = json.loads(l)
            teach.setdefault(r["category"], []).append(r)
    used_offs = {int(r["id"][5:]) for v in teach.values() for r in v}
    f = pd.read_parquet(f"{D}/features.parquet").merge(pd.read_parquet(f"{D}/tags.parquet"), on="off")
    f = f[(f.q >= 4) & (f.rep == 0) & (f.think == 0) & (f.a_tok_max <= 1500) & ~f.off.isin(used_offs)]
    rows, rep = [], Counter()
    for c, s in sh.items():
        budget = total * s
        tb = budget * TEACHER_FRAC
        pool = teach.get(c, [])
        rng.shuffle(pool)
        t = 0
        for r in pool:
            if t >= tb:
                break
            t += sum(EST(m["content"]) for m in r["messages"] if m["role"] == "assistant")
            rows.append(r)
        rep[c + "_teacher"] = int(t)
        g = f[f.c == c].sample(frac=1, random_state=7)
        if c == "code":
            g = pd.concat([g[g.vlevel.str.contains("execution")], g[~g.vlevel.str.contains("execution")]])
        if c == "math":
            g = g[g.vlevel.str.contains("source")]
        zh = g[g.lang == "zh"]; en = g[g.lang != "zh"]
        rest = budget - t
        zsel = zh[zh.a_tok.cumsum() <= rest * .3]
        esel = en[en.a_tok.cumsum() <= rest - zsel.a_tok.sum()]
        sel = pd.concat([zsel, esel])
        rep[c + "_orig"] = int(sel.a_tok.sum())
        with open(SRC, "rb") as fh:
            for off in sorted(sel.off.tolist()):
                fh.seek(off); d = json.loads(fh.readline())
                rows.append(dict(id=d["id"], source=d["source"], category=c, language=d["language"], messages=d["messages"]))
    rng.shuffle(rows)
    import os
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/train.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    val, vr = [], random.Random(3)
    for l in open(VAL):
        d = json.loads(l)
        if vr.random() < 0.06 and len(l) < 12000:
            val.append(dict(id=d["id"], source=d["source"], category="val_" + d["category"], language=d["language"], messages=d["messages"]))
    with open(f"{outdir}/val.jsonl", "w") as fo:
        for r in val:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(rep, rows=len(rows), val=len(val))))


if __name__ == "__main__":
    main()
