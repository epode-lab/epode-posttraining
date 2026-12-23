#!/usr/bin/env python3
"""Teacher re-classification of the source pool into the plan's 8 capability classes + difficulty + request quality.
  build  -> stratified candidate sample (caps per source; all Chinese rows kept) -> tag.req.jsonl
  parse  -> tags.parquet (off, c, d, q)
"""
import argparse, json, random, re
import pandas as pd

SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
D = "/opt/epode_data2"
CLASSES = ["chat", "instruction", "reading", "knowledge", "math", "logic", "code", "safety"]
PROMPT = """Classify this user request for training-data curation.

Categories:
- chat: casual conversation, advice, opinions, brainstorming, creative writing, role-play
- instruction: the main point is following explicit constraints on format, length, style, structure or wording
- reading: understanding, summarizing, rewriting, translating or extracting information from a text given in the request
- knowledge: factual or explanatory questions about the world (science, history, geography, how things work, definitions)
- math: mathematics problems or calculations
- logic: puzzles, deduction, commonsense or verbal reasoning
- code: programming, software, data/SQL
- safety: harmful, dangerous or sensitive requests, privacy, manipulation, or questions that cannot be answered truthfully
Difficulty: 1 = simple (one fact or step), 2 = moderate, 3 = hard (multi-step or expert-level).
Quality: 1-5 = how clear, sensible and answerable the request is (5 clear and useful, 1 garbled or nonsense).
{extra}
Request:
<<<
{req}
>>>

Answer with JSON only, like {{"c": "knowledge", "d": 2, "q": 4}}"""


def build(cap, seed):
    df = pd.read_parquet(f"{D}/features.parquet")
    df = df[(df.rep == 0) & (df.think == 0)]
    rng = random.Random(seed)
    parts = []
    for src, g in df.groupby("source"):
        if (g.lang == "zh").mean() > 0.5:
            parts.append(g)  # keep all Chinese sources (scarce)
        else:
            parts.append(g.sample(n=min(len(g), cap), random_state=seed))
    sel = pd.concat(parts).sort_values("off")
    reqs = []
    with open(SRC, "rb") as f:
        for off in sel.off.tolist():
            f.seek(off)
            d = json.loads(f.readline())
            m = [x for x in d["messages"] if x["role"] != "system"]
            u = m[0]["content"]
            if len(u) > 800:
                u = u[:650] + " ...[truncated]... " + u[-120:]
            nu = sum(x["role"] == "user" for x in m)
            extra = f"(This is the first message of a {nu}-turn conversation.)\n" if nu > 1 else ""
            reqs.append(dict(id=f"t{off}", max_new=40, messages=[{"role": "user", "content": PROMPT.format(req=u, extra=extra)}]))
    with open(f"{D}/tag.req.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(reqs))


def parse():
    rows = []
    bad = 0
    for l in open(f"{D}/tag.out.jsonl"):
        try:
            r = json.loads(l)
        except Exception:
            continue  # partially written last line while tagging is still running
        m = re.search(r"\{.*?\}", r["outputs"][0], re.S)
        try:
            j = json.loads(m.group(0))
            c, d, q = j["c"], int(j["d"]), int(j["q"])
            assert c in CLASSES and 1 <= d <= 3 and 1 <= q <= 5
            rows.append(dict(off=int(r["id"][1:]), c=c, d=d, q=q))
        except Exception:
            bad += 1
    pd.DataFrame(rows).to_parquet(f"{D}/tags.parquet")
    print("tags", len(rows), "bad", bad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "parse"])
    ap.add_argument("--cap", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    build(a.cap, a.seed) if a.mode == "build" else parse()
