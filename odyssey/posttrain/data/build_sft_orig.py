#!/usr/bin/env python3
"""build_sft_orig.py TEACHER_DIR OUT_DIR [MAX_LEN] [MAX_REPLY]: the same conversations as the teacher set (same ids, same train / dev split), but
with the ORIGINAL answers of the public datasets (/opt/posttrain_v1/data/raw/*.jsonl, and zh raw files if present) instead of the teacher's
concise answers. Lets one experiment compare answer styles on identical prompts. Rows whose original conversation has an empty reply, a reply
longer than MAX_REPLY tokens, or more than MAX_LEN tokens in total are dropped (reported per source)."""
import collections, glob, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TD, OUT = sys.argv[1], sys.argv[2]; MAX_LEN = int(sys.argv[3]) if len(sys.argv) > 3 else 2048; MAX_REPLY = int(sys.argv[4]) if len(sys.argv) > 4 else 900
R = None


def work(a):
    global R
    if R is None:
        from ody_chat import OdyRenderer; R = OdyRenderer()
    split, rid, src, msgs = a
    if not msgs or msgs[-1]["role"] != "assistant" or any(not m["content"].strip() for m in msgs): return ("drop_shape", src, None, split)
    if any(m["role"] == "assistant" and len(R.enc(m["content"])) > MAX_REPLY for m in msgs): return ("drop_long_reply", src, None, split)
    ids, mask = R.render(msgs)
    if len(ids) > MAX_LEN: return ("drop_long", src, None, split)
    return ("ok", src, dict(ids=ids, mask=mask, src=src, id=rid), split)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); want = {}
    for split in ("train", "dev"):
        for l in open(f"{TD}/{split}.jsonl"):
            r = json.loads(l); want[r["id"]] = (split, r["src"])
    def tasks():
        for f in sorted(glob.glob("/opt/posttrain_v1/data/raw/*.jsonl") + glob.glob("/data/pt/raw_extra/*.jsonl")):
            for l in open(f):
                i = l.find('"id": "'); rid = l[i + 7:l.find('"', i + 7)]
                if rid in want:
                    r = json.loads(l); yield (want[rid][0], rid, want[rid][1], r["messages"])
    st = collections.Counter(); rows = collections.Counter(); toks = collections.Counter(); sup = collections.Counter()
    with Pool(48) as p, open(f"{OUT}/train.jsonl", "w") as ft, open(f"{OUT}/dev.jsonl", "w") as fd:
        for tag, src, row, split in p.imap(work, tasks(), chunksize=256):
            st[f"{tag}:{src}"] += 1
            if row is None: continue
            (fd if split == "dev" else ft).write(json.dumps(row) + "\n")
            if split == "train": rows[src] += 1; toks[src] += len(row["ids"]); sup[src] += sum(row["mask"])
    missing = collections.Counter(s for i, (sp, s) in want.items()) - collections.Counter({k.split(":")[1]: v for k, v in st.items()})
    man = dict(train_rows=sum(rows.values()), train_tokens=sum(toks.values()), supervised_tokens=sum(sup.values()), dropped={k: v for k, v in st.items() if not k.startswith("ok")},
               not_found_in_raw=dict(missing), by_source={k: dict(rows=rows[k], tokens=toks[k], supervised=sup[k]) for k in sorted(rows)})
    json.dump(man, open(f"{OUT}/MANIFEST.json", "w"), indent=1); print(json.dumps(man))
