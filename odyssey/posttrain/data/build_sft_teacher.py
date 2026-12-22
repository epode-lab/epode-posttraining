#!/usr/bin/env python3
"""build_sft_teacher.py OUT_DIR [MAX_LEN]: trainer rows from the teacher-made data of the 12-20 post-training night
(/data/posttrain_b300_backup/data): teacher_v1/teacher_out_all.jsonl and teacher_v1_zh/teacher_out.jsonl (conversations answered by the
local teacher Qwen3.8-27B: concise answers; maths as short steps with a boxed result) and ifsft_rows.jsonl (constraint prompts whose
teacher answer passed the instruction checkers). A conversation is kept only if every teacher turn ended naturally (finish == stop).
Rendered in the Odyssey chat layout; 1 row in 400 (by id hash) goes to dev.jsonl. MANIFEST.json has rows / tokens per source."""
import collections, hashlib, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = "/data/posttrain_b300_backup/data"; OUT = sys.argv[1]; MAX_LEN = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
R = None


def work(line_kind):
    global R
    if R is None:
        from ody_chat import OdyRenderer; R = OdyRenderer()
    l, kind = line_kind; r = json.loads(l)
    if kind == "teacher":
        t = r.get("teacher") or {}
        if not t.get("messages") or any(f != "stop" for f in t.get("finish", ["x"])): return ("drop_unfinished", None)
        msgs = t["messages"]
    else: msgs = r["messages"]
    if not msgs or msgs[-1]["role"] != "assistant" or any(not m["content"].strip() for m in msgs): return ("drop_shape", None)
    ids, mask = R.render(msgs)
    if len(ids) > MAX_LEN: return ("drop_long", None)
    src = (r.get("id") or "x").rsplit("_", 1)[0]
    dev = int(hashlib.sha256((r.get("id") or l[:80]).encode()).hexdigest()[:8], 16) % 400 == 0
    return ("dev" if dev else "train", dict(ids=ids, mask=mask, src=src, id=r.get("id"), domain=r.get("domain"), lang=r.get("language")))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    def lines():
        for f, kind in ((f"{D}/teacher_v1/teacher_out_all.jsonl", "teacher"), (f"{D}/teacher_v1_zh/teacher_out.jsonl", "teacher"), (f"{D}/ifsft_rows.jsonl", "plain")):
            for l in open(f): yield (l, kind)
    st = collections.Counter(); rows = collections.Counter(); toks = collections.Counter(); sup = collections.Counter(); seen = set()
    with Pool(48) as p, open(f"{OUT}/train.jsonl", "w") as ft, open(f"{OUT}/dev.jsonl", "w") as fd:
        for tag, row in p.imap(work, lines(), chunksize=256):
            if row is None: st[tag] += 1; continue
            if row["id"] in seen: st["drop_dup_id"] += 1; continue
            seen.add(row["id"]); st[tag] += 1; (fd if tag == "dev" else ft).write(json.dumps(row) + "\n")
            if tag == "train": rows[row["src"]] += 1; toks[row["src"]] += len(row["ids"]); sup[row["src"]] += sum(row["mask"])
    man = dict(status=dict(st), train_rows=sum(rows.values()), train_tokens=sum(toks.values()), supervised_tokens=sum(sup.values()),
               by_source={k: dict(rows=rows[k], tokens=toks[k], supervised=sup[k]) for k in sorted(rows)})
    json.dump(man, open(f"{OUT}/MANIFEST.json", "w"), indent=1); print(json.dumps(man))
