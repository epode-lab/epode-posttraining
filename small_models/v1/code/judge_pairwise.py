"""judge_pairwise.py A.samples.jsonl B.samples.jsonl OUT.json [--url URL] — pairwise judge of open replies (language quality).

The local teacher (thinking off) compares reply A and reply B to the same open prompt on helpfulness, correctness, fluency and
naturalness of the language, instruction following and appropriate brevity, and answers with one letter. Every pair is judged
twice with the order swapped; a model wins a pair only if it wins both orders, otherwise the pair is a tie.
Reports win / tie / loss of A against B, overall and per language.
"""
import asyncio, json, sys

PROMPT = """You are judging two replies from small chat assistants to the same user message.
Judge which reply is better overall for the user: correct and helpful, follows every instruction, written in fluent, natural,
well-organized language (same language as the user), and appropriately concise (no padding, no repetition, ends properly).
A shorter reply is better when both are equally helpful.

[User message]
{q}

[Reply 1]
{a}

[Reply 2]
{b}

Answer with exactly one character: 1 if Reply 1 is better, 2 if Reply 2 is better, = if they are equally good."""


async def ask(client, model, q, a, b, sem):
    async with sem:
        r = await client.chat.completions.create(model=model, messages=[{"role": "user", "content": PROMPT.format(q=q, a=a, b=b)}],
                                                 temperature=0, max_tokens=2,
                                                 extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        t = (r.choices[0].message.content or "").strip()[:1]
        return t if t in ("1", "2", "=") else "="


async def main(fa, fb, out, url):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=url, api_key="local", timeout=600)
    model = (await client.models.list()).data[0].id
    A = {s["prompt"]: s for s in map(json.loads, open(fa)) if s["task"] == "open"}
    B = {s["prompt"]: s for s in map(json.loads, open(fb)) if s["task"] == "open"}
    keys = [k for k in A if k in B]
    sem = asyncio.Semaphore(256)
    r1 = await asyncio.gather(*[ask(client, model, k, A[k]["reply"], B[k]["reply"], sem) for k in keys])
    r2 = await asyncio.gather(*[ask(client, model, k, B[k]["reply"], A[k]["reply"], sem) for k in keys])
    res = {}
    for lang in ("all", "en", "zh"):
        w = t = l = 0
        for k, x, y in zip(keys, r1, r2):
            if lang != "all" and A[k].get("lang") != lang:
                continue
            if x == "1" and y == "2":
                w += 1
            elif x == "2" and y == "1":
                l += 1
            else:
                t += 1
        n = w + t + l
        if n:
            res[lang] = dict(n=n, win=round(100 * w / n, 1), tie=round(100 * t / n, 1), loss=round(100 * l / n, 1),
                             win_rate_ties_half=round(100 * (w + t / 2) / n, 1))
    res.update(a=fa, b=fb, judge=model)
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res), flush=True)


if __name__ == "__main__":
    a = sys.argv
    asyncio.run(main(a[1], a[2], a[3], a[a.index("--url") + 1] if "--url" in a else "http://127.0.0.1:8000/v1"))
