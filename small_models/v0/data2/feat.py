#!/usr/bin/env python3
"""Per-conversation features of the audited source release (train split) for re-classification / selection.
CPU only. Output: /opt/epode_data2/features.parquet (+ row byte offsets for random access)."""
import json, os, re, sys
from multiprocessing import Pool

sys.path.insert(0, "/opt/epode_posttrain_upgrade_20261126")
sys.path.insert(0, "/opt/epode_ev2/code/ev2")
SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
OUT = "/opt/epode_data2"
CJK = re.compile(r"[一-鿿]")
enc = None


def init():
    global enc, rep
    from small_models.pack_native import native_encoder
    from tasks import rep_abnormal
    enc = native_encoder("/opt/keyframe-v12-20261106/tok/bpe49152.json")
    rep = rep_abnormal


def feat(args):
    off, line = args
    d = json.loads(line)
    m = d["messages"]
    asst = [x["content"] for x in m if x["role"] == "assistant"]
    users = [x["content"] for x in m if x["role"] == "user"]
    at = [len(enc(a)) for a in asst]
    ut = sum(len(enc(u)) for u in users)
    allc = "".join(asst)
    v = d.get("verification") or {}
    return dict(off=off, id=d["id"], source=d["source"], cat=d["category"], lang=d["language"], gid=d["group_id"],
                n_asst=len(asst), sys=int(m[0]["role"] == "system"), u0_chars=len(users[0]) if users else 0,
                u_tok=ut, a_tok=sum(at), a_tok_max=max(at) if at else 0, a_tok_last=at[-1] if at else 0,
                rep=int(any(rep(a) for a in asst)), cjk=len(CJK.findall(allc)) / max(1, len(allc)),
                think=int("<think>" in allc), boxed=int("\\boxed" in allc), code_block=int("```" in allc),
                vlevel=str(v.get("level", "")), vprio=int(v.get("data_priority", -1) or -1),
                warn=";".join(map(str, d.get("quality_warnings") or [])), ncc=len(d.get("constraint_checks") or []))


def lines():
    with open(SRC, "rb") as f:
        off = 0
        for raw in f:
            yield off, raw.decode()
            off += len(raw)


if __name__ == "__main__":
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    rows = []
    with Pool(int(os.environ.get("NPROC", "14")), initializer=init) as p:
        for i, r in enumerate(p.imap(feat, lines(), chunksize=256)):
            rows.append(r)
            if i % 200000 == 0:
                print(i, flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(f"{OUT}/features.parquet")
    print("done", len(df), df.a_tok.sum())
