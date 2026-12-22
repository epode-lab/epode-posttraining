#!/usr/bin/env python3
"""Stage-3 targeted repair mix: verified IF (single + multi-turn stacking) + exam-train knowledge + replay of S1 behaviour
and S2 distillation (anti-forgetting). usage: select_stage3.py MODEL TOTAL_LOSS_TOKENS OUT_DIR"""
import json, random, sys
D = "/opt/epode_data2"
VAL = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.val.jsonl"
SHARE = {"ifv": .40, "kn": .25, "beh": .15, "s2": .20}
EST = lambda s: len(s) / (1.4 if sum('一' <= ch <= '鿿' for ch in s[:400]) > 100 else 3.6)


def toks(r):
    return sum(EST(m["content"]) for m, k in zip([m for m in r["messages"] if m["role"] == "assistant"], r.get("loss") or [1] * 99) if k)


def main():
    model, total, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    import os
    if os.environ.get("S3_SHARE"):
        SHARE.update(json.loads(os.environ["S3_SHARE"]))
    max_if_turns = int(os.environ.get("S3_MAX_IF_TURNS", "3"))
    rng = random.Random(11)
    pools = {"ifv": f"{D}/ifgen_verified.jsonl", "kn": f"{D}/kngen_verified.jsonl", "beh": f"{D}/behavior/behavior_v1.jsonl",
             "s2": f"{D}/mix/s2_{'verse' if model == 'canto' else model}/src/train.jsonl"}
    rows, rep = [], {}
    for k, path in pools.items():
        rs = [json.loads(l) for l in open(path)]
        if k == "ifv":
            rs = [r for r in rs if len(r["messages"]) // 2 <= max_if_turns]
        rng.shuffle(rs)
        b, t = total * SHARE[k], 0
        for r in rs:
            if t >= b:
                break
            t += toks(r); rows.append(r)
        rep[k] = int(t)
    rng.shuffle(rows)
    import os
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vr = random.Random(5)
    with open(f"{out}/val.jsonl", "w") as f:
        for l in open(VAL):
            if vr.random() < 0.05 and len(l) < 12000:
                d = json.loads(l)
                f.write(json.dumps(dict(id=d["id"], source=d["source"], category="val", language=d["language"], messages=d["messages"]),
                                   ensure_ascii=False) + "\n")
    print(json.dumps(dict(rep, rows=len(rows))))


if __name__ == "__main__":
    main()
