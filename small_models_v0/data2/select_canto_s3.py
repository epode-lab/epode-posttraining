#!/usr/bin/env python3
"""Canto Stage-3 math/code repair mix (from the Canto S2 checkpoint): verified concise math/code solutions from
Qwen3-30B-A3B-Instruct-2507 (math answer-checked, code unit-tested) + replay of the S2 chat mix + behaviour/multi-turn data,
so code/math improve without losing chat, IF and multi-turn skills. usage: select_canto_s3.py TOTAL OUT_DIR"""
import json, os, random, sys

D = "/opt/epode_data2"
VAL = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.val.jsonl"
SHARE = {"mathcode": .40, "s2": .35, "beh": .12, "ifv": .13}
EST = lambda s: len(s) / (1.6 if sum('一' <= ch <= '鿿' for ch in s[:400]) > 100 else 4.0)


def toks(r):
    return sum(EST(m["content"]) for m, k in zip([m for m in r["messages"] if m["role"] == "assistant"], r.get("loss") or [1] * 99) if k)


def main():
    total, out = float(sys.argv[1]), sys.argv[2]
    rng = random.Random(41)
    pools = {"mathcode": f"{D}/rgen_chat_verified.jsonl", "s2": os.environ.get("S2_SRC", f"{D}/mix/s2_canto/src/train.jsonl"),
             "beh": f"{D}/behavior/behavior_v1.jsonl", "ifv": f"{D}/ifgen_verified.jsonl"}
    rows, rep = [], {}
    for k, path in pools.items():
        rs = [json.loads(l) for l in open(path)]
        if k == "ifv":  # multi-turn constraint stacking is where S2 lost ground
            rs = [r for r in rs if len(r["messages"]) // 2 >= 2] + [r for r in rs if len(r["messages"]) // 2 < 2]
            head, tail = rs[: len(rs) // 2], rs[len(rs) // 2:]
            rng.shuffle(head); rng.shuffle(tail); rs = head + tail
        else:
            rng.shuffle(rs)
        b, t = total * SHARE[k], 0
        for r in rs:
            if t >= b:
                break
            t += toks(r); rows.append(r)
        rep[k] = int(t)
    rng.shuffle(rows)
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vr = random.Random(9)
    with open(f"{out}/val.jsonl", "w") as f:
        for l in open(VAL):
            if vr.random() < 0.05 and len(l) < 12000:
                d = json.loads(l)
                f.write(json.dumps(dict(id=d["id"], source=d["source"], category="val", language=d["language"], messages=d["messages"]),
                                   ensure_ascii=False) + "\n")
    print(json.dumps(dict(rep, rows=len(rows))))


if __name__ == "__main__":
    main()
