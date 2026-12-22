#!/usr/bin/env python3
"""Teacher-as-judge quality filter for replies that cannot be verified by a program (chat / reading / knowledge / logic).
  build OUT_NAME FILE[:N] ...  -> judge requests (last user turn + reply, up to N rows per file)
  parse OUT_NAME               -> {row_id: score} json; downstream mixes keep score >= 8
"""
import json, random, re, sys

D = "/opt/epode_data2"
PROMPT = """You are a strict reviewer of AI assistant replies used to train small chat models.
Rate the ASSISTANT REPLY to the USER REQUEST from 1 to 10.
10 = fully correct, follows every instruction, complete but concise, natural, well organized, no repetition, same language as the user.
Deduct heavily for: factual or reasoning errors, ignoring constraints, padding or repetition, unnecessary disclaimers, wrong language,
copying the request instead of answering, unfinished or truncated text.
{ctx}USER REQUEST:
<<<
{u}
>>>
ASSISTANT REPLY:
<<<
{a}
>>>
Answer with JSON only: {{"score": <1-10>}}"""


def clip(s, n):
    return s if len(s) <= n else s[: n - 200] + " …[truncated]… " + s[-150:]


def build(name, specs):
    reqs = []
    for spec in specs:
        path, n = (spec.split(":") + [None])[:2]
        rows = [json.loads(l) for l in open(path)]
        if n:
            random.Random(3).shuffle(rows); rows = rows[: int(n)]
        for r in rows:
            m = r["messages"]
            if m[-1]["role"] != "assistant":
                continue
            u = m[-2]["content"]
            prev = [x for x in m[:-2] if x["role"] in ("user", "assistant")]
            ctx = ("EARLIER CONVERSATION (for context):\n<<<\n" + clip("\n".join(f"{x['role']}: {x['content']}" for x in prev), 1500) + "\n>>>\n") if prev else ""
            reqs.append(dict(id=r["id"], max_new=20, messages=[{"role": "user", "content": PROMPT.format(ctx=ctx, u=clip(u, 2500), a=clip(m[-1]["content"], 3500))}]))
    with open(f"{D}/judge_{name}.req.jsonl", "w") as f:
        for q in reqs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print("judge requests", len(reqs))


def parse(name):
    out, bad = {}, 0
    for l in open(f"{D}/judge_{name}.out.jsonl"):
        o = json.loads(l)
        m = re.search(r'"score"\s*:\s*(\d+)', o["outputs"][0])
        if m:
            out[o["id"]] = int(m.group(1))
        else:
            bad += 1
    json.dump(out, open(f"{D}/judge_{name}.scores.json", "w"))
    from collections import Counter
    print("scored", len(out), "bad", bad, sorted(Counter(out.values()).items()))


if __name__ == "__main__":
    build(sys.argv[2], sys.argv[3:]) if sys.argv[1] == "build" else parse(sys.argv[2])
