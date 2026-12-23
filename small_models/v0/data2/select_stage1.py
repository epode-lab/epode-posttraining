#!/usr/bin/env python3
"""Stage-1 behaviour warm-up mix (chat / role / instruction / stopping), per model, by assistant LOSS tokens.
usage: select_stage1.py NAME TOTAL_LOSS_TOKENS OUT_DIR"""
import json, random, sys
from collections import Counter
import pandas as pd

D = "/opt/epode_data2"
SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
VAL = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.val.jsonl"
POOL = {
    "chat": ["smoltalk-smollm3_smol-magpie-ultra", "OpenAssistant", "smoltalk-smollm3_systemchats-30k",
             "allenai/olmo-3-instruct-tagged-wildchat-only-topic-filtered", "opencsg/smoltalk-chinese:role-playing",
             "opencsg/smoltalk-chinese:brainstorming", "opencsg/smoltalk-chinese:planning", "opencsg/smoltalk-chinese:creative-writing"],
    "instruction": ["Dolci Instruct Precise IF", "if_verified", "tulu_if", "smol_constraints", "opencsg/smoltalk-chinese:format-constrain",
                    "multi-turn-reasoning-if", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v2:reasoning_off"],
    "reading": ["smoltalk-smollm3_smol-rewrite", "smoltalk-smollm3_smol-summarize", "opencsg/smoltalk-chinese:editing",
                "opencsg/smoltalk-chinese:rewrite", "opencsg/smoltalk-chinese:summary", "opencsg/smoltalk-chinese:document-qa"],
    "knowledge": ["r16_sem_v2", "opencsg/smoltalk-chinese:information-seeking"],
}
SHARE = {"behavior": .45, "chat": .20, "instruction": .20, "reading": .10, "knowledge": .05}
ZH_MIN = .30


def take(df, budget, seed, zh_min=ZH_MIN):
    df = df.sample(frac=1, random_state=seed)
    zh, en = df[df.lang == "zh"], df[df.lang != "zh"]
    out, t = [], 0
    zb = budget * zh_min
    for part, b in ((zh, zb), (en, budget - min(zb, zh.a_tok.sum()))):
        c = part.a_tok.cumsum()
        out.append(part[c <= b])
    return pd.concat(out)


def main():
    name, total, outdir = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    seed = 20261126 + (hash(name) % 1000)
    f = pd.read_parquet(f"{D}/features.parquet")
    f = f[(f.rep == 0) & (f.think == 0) & (f.a_tok_max <= 700) & (f.u_tok <= 2000)]
    rows, rep = [], Counter()
    for cls, srcs in POOL.items():
        sel = take(f[f.source.isin(srcs)], total * SHARE[cls], seed)
        rep[cls] = int(sel.a_tok.sum())
        with open(SRC, "rb") as fh:
            for off in sorted(sel.off.tolist()):
                fh.seek(off); d = json.loads(fh.readline())
                rows.append(dict(id=d["id"], source=d["source"], category="s1_" + cls, language=d["language"], messages=d["messages"]))
    beh = [json.loads(l) for l in open(f"{D}/behavior/behavior_v1.jsonl")]
    random.Random(seed).shuffle(beh)
    hold = beh[:600]
    budget, t = total * SHARE["behavior"], 0
    for r in beh[600:]:
        if t >= budget:
            break
        t += sum(len(m["content"]) for m, k in zip([m for m in r["messages"] if m["role"] == "assistant"], r["loss"]) if k) / 2.6
        r["category"] = "s1_behavior"
        rows.append(r)
    rep["behavior_est"] = int(t)
    random.Random(seed + 1).shuffle(rows)
    import os
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/train.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    # validation: same sources from the VAL split + held-out behaviour dialogues
    allsrc = {s for v in POOL.values() for s in v}
    val, rng = [], random.Random(seed + 2)
    for l in open(VAL):
        d = json.loads(l)
        if d["source"] in allsrc and rng.random() < 0.08 and len(l) < 12000:
            val.append(dict(id=d["id"], source=d["source"], category="val", language=d["language"], messages=d["messages"]))
    val += [dict(r, category="val_behavior") for r in hold]
    with open(f"{outdir}/val.jsonl", "w") as fo:
        for r in val:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(rep, train_rows=len(rows), val_rows=len(val))))


if __name__ == "__main__":
    main()
