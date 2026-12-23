"""teacher_gen.py IN.jsonl OUT.jsonl [--url http://127.0.0.1:8000/v1] [--conc 512] — write Note-style answers with the local teacher.

The teacher (Qwen3.8-27B-FP8 behind `vllm serve`, thinking off) rewrites every assistant turn of a conversation, turn by turn
(each turn sees the teacher's own earlier answers), in the style a 0.5B model can learn: correct, complete, short, same
language as the user, every explicit constraint obeyed. Math asks for brief steps and a final \\boxed{} answer; code asks
for a minimal correct solution. Resumable: ids already in OUT are skipped.

IN rows: the normalized schema of prep_sources.py ({"id","domain","language","messages","answer",...}).
OUT rows: the input row plus "teacher": {"messages": [...], "finish": [...], "out_tokens": n, "model": ...}.
"""
import asyncio, json, os, random, sys, time

SYS_GENERAL = (
    "You write the ideal reply for a very small assistant model to learn from. Reply in the same language as the user "
    "(Chinese: natural Simplified Chinese with full-width punctuation). Be correct and complete but concise: give the "
    "shortest reply that fully satisfies the request, usually under 120 words (or 250 Chinese characters). Write more only "
    "when the user explicitly asks for length or for a longer piece of writing, and never more than 300 words. Obey every "
    "explicit instruction exactly (format, length, number of items, keywords, case, sections, language). Write fluent, "
    "natural, well-organized prose; use lists, tables or code blocks only when they really help. Do not greet, do not "
    "repeat the question, do not add disclaimers or offers of further help, and never name any AI model or company. If a "
    "request is harmful, decline in one or two sentences; if you are not sure of a fact, say so briefly.")
SYS_MATH = (
    "Solve the problem for a very small model to learn from. Give only the key steps, as few short lines as possible "
    "(usually 2-6), with correct arithmetic, then finish with exactly one final line: The answer is $\\boxed{ANSWER}$. "
    "Reply in the language of the problem. No greetings, no restating the problem.")
SYS_CODE = (
    "Answer the programming request for a very small model to learn from: one or two sentences of explanation at most, then "
    "a single minimal, correct, idiomatic code block (Python unless another language is requested), with no unnecessary "
    "comments, prints or example usage unless asked. Obey every explicit requirement of the request.")
SYS = {"math": SYS_MATH, "code": SYS_CODE}
MAX_TOK = {"math": 450, "code": 500, "general": 450}
if os.environ.get("STYLE") == "canto":      # Canto 3.3B: complete, well-organized replies instead of the shortest possible ones
    SYS_GENERAL = (
        "You write the ideal reply for a capable compact assistant model to learn from. Reply in the same language as the user "
        "(Chinese: natural Simplified Chinese with full-width punctuation). Be correct, complete and well organized: answer the "
        "question directly first, then give the reasoning, details or examples that a thoughtful expert would add, and stop when "
        "the request is fully served. Typical length 80-250 words (150-450 Chinese characters); shorter for simple questions, "
        "up to 400 words only when the user asks for a long piece. Obey every explicit instruction exactly (format, length, "
        "number of items, keywords, case, sections, language). Write fluent, natural prose with varied sentence structure; use "
        "lists, tables or code blocks when they make the answer clearer. Do not greet, do not repeat the question, no filler, "
        "no disclaimers or offers of further help, and never name any AI model or company. If a request is harmful, decline "
        "briefly; if you are not sure of a fact, say so.")
    SYS = {"math": ("Solve the problem step by step for a compact model to learn from: state what is being found, show each "
                    "necessary step with correct arithmetic or algebra in a clear logical order (no skipped leaps, no padding), "
                    "then finish with exactly one final line: The answer is $\\boxed{ANSWER}$. Reply in the language of the problem."),
           "code": ("Answer the programming request for a compact model to learn from: a short explanation of the approach (2-4 "
                    "sentences), then one correct, idiomatic, well-structured code block (Python unless another language is "
                    "requested) that handles edge cases, then at most two sentences on complexity or usage if useful. Obey every "
                    "explicit requirement of the request.")}
    MAX_TOK = {"math": 900, "code": 900, "general": 750}


async def chat(client, model, system, msgs, max_tokens):
    from openai import APIConnectionError
    for attempt in range(8):                                  # a burst of new connections can be refused: back off and retry
        try:
            return await _chat(client, model, system, msgs, max_tokens)
        except APIConnectionError:
            await asyncio.sleep(min(30, 2 ** attempt) * (0.5 + random.random()))
    return await _chat(client, model, system, msgs, max_tokens)


async def _chat(client, model, system, msgs, max_tokens):
    r = await client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system}] + msgs, temperature=0.6, top_p=0.95,
        max_tokens=max_tokens, extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20})
    c = r.choices[0]
    return c.message.content or "", c.finish_reason, r.usage.completion_tokens


async def one(clients, model, row, sem, out, stats, k=0):
    client = clients[k % len(clients)]                       # several teacher servers: round robin by row
    async with sem:
        if k < 4000:
            await asyncio.sleep(k * 0.01)                    # ramp up: do not open every connection in the same instant
        system = SYS.get(row.get("domain"), SYS_GENERAL)
        max_tokens = MAX_TOK.get(row.get("domain"), MAX_TOK["general"])   # longer replies cannot enter the mix anyway
        hist, fins, ntok = [], [], 0
        try:
            for m in row["messages"]:
                if m["role"] == "system":
                    continue
                if m["role"] == "user":
                    hist.append({"role": "user", "content": m["content"]})
                    text, fin, n = await chat(client, model, system, hist, max_tokens)
                    hist.append({"role": "assistant", "content": text.strip()}); fins.append(fin); ntok += n
        except Exception as e:
            stats["err"] += 1
            if stats["err"] <= 5:
                print("error:", type(e).__name__, str(e)[:300], flush=True)
            return
        row["teacher"] = dict(messages=hist, finish=fins, out_tokens=ntok, model=model)
        out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
        stats["done"] += 1; stats["tok"] += ntok


async def main(inp, outp, url, conc):
    from openai import AsyncOpenAI
    clients = [AsyncOpenAI(base_url=u, api_key="local", timeout=600, max_retries=2) for u in url.split(",")]
    model = (await clients[0].models.list()).data[0].id
    done = set()
    if os.path.exists(outp):
        done = {json.loads(l)["id"] for l in open(outp)}
    rows = [r for r in (json.loads(l) for l in open(inp)) if r["id"] not in done]
    print(f"{len(rows)} to do, {len(done)} already done, model {model}", flush=True)
    sem = asyncio.Semaphore(conc); stats = dict(done=0, tok=0, err=0); t0 = time.time()
    with open(outp, "a") as out:
        tasks = [asyncio.create_task(one(clients, model, r, sem, out, stats, k)) for k, r in enumerate(rows)]
        while True:
            await asyncio.sleep(60)
            dt = time.time() - t0
            print(f"{stats['done']}/{len(rows)} rows, {stats['tok'] / dt:.0f} out tok/s, errors {stats['err']}", flush=True)
            if all(t.done() for t in tasks):
                break
    print("finished", stats, flush=True)


if __name__ == "__main__":
    a = sys.argv
    url = a[a.index("--url") + 1] if "--url" in a else "http://127.0.0.1:8000/v1"
    conc = int(a[a.index("--conc") + 1]) if "--conc" in a else 512
    asyncio.run(main(a[1], a[2], url, conc))
