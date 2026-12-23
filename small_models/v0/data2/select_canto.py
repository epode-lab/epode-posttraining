#!/usr/bin/env python3
"""Canto Chat SFT mix (from the special-token-fixed base): only 30B-teacher data that passed a program check or the judge,
plus judged-quality original pool answers to reach the plan's class shares. usage: select_canto.py TOTAL OUT_DIR"""
import json, os, random, sys
import pandas as pd

D = "/opt/epode_data2"
SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
VAL = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.val.jsonl"
SHARE = {"chat": .22, "instruction": .20, "reading": .13, "knowledge": .15, "math": .12, "logic": .08, "code": .07, "safety": .03}
EST = lambda s: len(s) / (1.6 if sum('一' <= ch <= '鿿' for ch in s[:400]) > 100 else 4.0)  # cl100k tokens (rough)


def toks(r):
    return sum(EST(m["content"]) for m, k in zip([m for m in r["messages"] if m["role"] == "assistant"], r.get("loss") or [1] * 99) if k)


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def main():
    total, out = float(sys.argv[1]), sys.argv[2]
    rng = random.Random(21)
    scores = json.load(open(f"{D}/judge_d3.scores.json")) if os.path.exists(f"{D}/judge_d3.scores.json") else None
    d3 = [r for r in load(f"{D}/distill3_teacher.jsonl") if scores is None or scores.get(r["id"], 0) >= 8]
    verified = {"distill3": d3, "ifv": load(f"{D}/ifgen_verified.jsonl"), "kn": load(f"{D}/kngen_verified.jsonl"),
                "mathcode": load(f"{D}/rgen_chat_verified.jsonl"), "beh": load(f"{D}/behavior/behavior_v1.jsonl")}
    cls_of = {"ifv": "instruction", "kn": "knowledge", "beh": "chat"}
    used = {c: 0.0 for c in SHARE}
    rows, rep = [], {}
    for k, rs in verified.items():
        t = 0
        for r in rs:
            c = cls_of.get(k) or (r.get("category") if r.get("category") in SHARE else "chat")
            x = toks(r); used[c] += x; t += x
            rows.append(r)
        rep[k] = int(t)
    # fill each class from judged-quality original pool answers (teacher-tag quality >= 4), excluding prompts already used
    used_offs = {int(r["id"][5:]) for r in d3 if r["id"].startswith("dst_d")}
    f = pd.read_parquet(f"{D}/features.parquet").merge(pd.read_parquet(f"{D}/tags.parquet"), on="off")
    f = f[(f.q >= 4) & (f.rep == 0) & (f.think == 0) & (f.a_tok_max <= 1800) & ~f.off.isin(used_offs)]
    fill = {}
    with open(SRC, "rb") as fh:
        for c, s in SHARE.items():
            need = total * s - used[c]
            if need <= 0:
                continue
            g = f[f.c == c].sample(frac=1, random_state=5)
            if c == "code":
                g = pd.concat([g[g.vlevel.str.contains("execution")], g[~g.vlevel.str.contains("execution")]])
            if c == "math":
                g = g[g.vlevel.str.contains("source")]
            zh, en = g[g.lang == "zh"], g[g.lang != "zh"]
            # note-tokenizer counts in features ~ 1.1x cl100k counts; good enough for budgeting
            z = zh[zh.a_tok.cumsum() <= need * .4]; e = en[en.a_tok.cumsum() <= need - z.a_tok.sum()]
            sel = pd.concat([z, e]); fill[c] = int(sel.a_tok.sum())
            for off in sorted(sel.off.tolist()):
                fh.seek(off); d = json.loads(fh.readline())
                rows.append(dict(id=d["id"], source=d["source"], category=c, language=d["language"], messages=d["messages"]))
    rng.shuffle(rows)
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/train.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    vr = random.Random(9)
    with open(f"{out}/val.jsonl", "w") as fo:
        for l in open(VAL):
            if vr.random() < 0.05 and len(l) < 12000:
                d = json.loads(l)
                fo.write(json.dumps(dict(id=d["id"], source=d["source"], category="val", language=d["language"], messages=d["messages"]),
                                    ensure_ascii=False) + "\n")
    print(json.dumps(dict(verified=rep, pool_fill=fill, rows=len(rows), judged=scores is not None)))


if __name__ == "__main__":
    main()
