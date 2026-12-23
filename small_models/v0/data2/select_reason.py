#!/usr/bin/env python3
"""Canto Reasoning SFT mix: verified long-reasoning math/code (Qwen3-30B-A3B-Thinking-2507, answer-checked / unit-tested)
plus a replay slice of the Canto chat (S2) mix so ordinary chat, instruction following and stopping are kept.
usage: select_reason.py CHAT_SHARE OUT_DIR   (CHAT_SHARE = fraction of supervised tokens taken from chat replay)"""
import json, os, random, sys

D = "/opt/epode_data2"
VAL = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.val.jsonl"
EST = lambda s: len(s) / (1.6 if sum('一' <= ch <= '鿿' for ch in s[:400]) > 100 else 4.0)


def toks(r):
    return sum(EST(m["content"]) for m, k in zip([m for m in r["messages"] if m["role"] == "assistant"], r.get("loss") or [1] * 99) if k)


def main():
    share, out = float(sys.argv[1]), sys.argv[2]
    rng = random.Random(31)
    think = [json.loads(l) for l in open(f"{D}/rgen_think_verified.jsonl")]
    t_think = sum(toks(r) for r in think)
    chat = [json.loads(l) for l in open(f"{D}/mix/s2_canto/src/train.jsonl")]
    rng.shuffle(chat)
    budget, t, rows = t_think * share / (1 - share), 0, list(think)
    for r in chat:
        if t >= budget:
            break
        if any("<think>" in m["content"] for m in r["messages"]):
            continue
        t += toks(r); rows.append(r)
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
    from collections import Counter
    print(json.dumps(dict(think_rows=len(think), think_tok=int(t_think), chat_rows=len(rows) - len(think), chat_tok=int(t),
                          think_by=Counter(r["category"] for r in think))))


if __name__ == "__main__":
    main()
