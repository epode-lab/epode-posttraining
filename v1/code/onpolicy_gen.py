"""onpolicy_gen.py MODEL_DIR ROWS.jsonl OUT.jsonl [--max-rows N] [--samples K --temperature T] — let the model answer its own
training-pool prompts and mark what goes wrong (round 2: error mining; round 3: math RFT).

ROWS are teacher raw rows (normalized schema, teacher conversation, "domain", gold "answer" for math). The model answers the LAST
user turn given the earlier turns (teacher replies as history). Default: one greedy answer per row. With --samples K: K sampled
answers per row (math RFT). Every answer gets flags:
  nostop  no end-of-turn token within the limit        loop   looping text
  long    more than 1.6x the teacher's reply + 40 tokens  wrong  math answer does not match the gold answer (math rows only)
OUT rows: {"id","domain","src","messages"(context),"teacher","answers":[{"text","tokens","stop","flags":[...],"ok":bool}]}
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from chat_render import Renderer
from chat_eval import correct, loops


@torch.no_grad()
def gen(model, R, prompts, max_new, bs, dev, sample=None):
    import time
    outs = [None] * len(prompts); t0 = time.time()
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for s in range(0, len(order), bs):
        if s and (s // bs) % 5 == 0:
            print(f"gen {s}/{len(order)} rows, {s / (time.time() - t0):.1f} rows/s", flush=True)
        idx = order[s:s + bs]; seqs = [prompts[i] for i in idx]; T = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), T), R.EOT, dtype=torch.long); att = torch.zeros_like(ids)
        for r, x in enumerate(seqs):
            ids[r, T - len(x):] = torch.tensor(x); att[r, T - len(x):] = 1
        kw = dict(do_sample=True, temperature=sample, top_p=0.95) if sample else dict(do_sample=False)
        g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new, eos_token_id=R.stop_ids, pad_token_id=R.EOT, **kw)
        for r, i in enumerate(idx):
            new = g[r, T:].tolist(); cut = next((k for k, t in enumerate(new) if t in R.stop_ids), len(new))
            outs[i] = (R.tok.decode(new[:cut]), cut < len(new), cut)
    return outs


def main(model_dir, rows_path, out, max_rows, k, temp):
    from transformers import AutoModelForCausalLM
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    R = Renderer(os.path.join(model_dir, "tokenizer.json"))
    canto = R.kind == "canto"                       # a batch runs until its slowest row stops: keep the limits tight
    max_new, bs = (640, 128) if canto else (384, 256)
    if canto and max_rows > 6000:
        max_rows = 6000
    rows = [json.loads(l) for l in open(rows_path)][:max_rows]
    ctxs, teach = [], []
    for r in rows:
        m = r["messages"]; assert m[-1]["role"] == "assistant"
        ctxs.append(m[:-1]); teach.append(m[-1]["content"])
    prompts = [R.prompt(c) for c in ctxs]
    keep = [i for i, p in enumerate(prompts) if len(p) <= 1500]
    reps = k if k else 1
    res = [[] for _ in rows]
    for _ in range(reps):
        o = gen(model, R, [prompts[i] for i in keep], max_new, bs, dev, temp if k else None)
        for i, (text, stop, n) in zip(keep, o):
            r = rows[i]; flags = []
            if not stop:                                  # no end token within max_new tokens
                flags.append("nostop")
            if loops(text):
                flags.append("loop")
            if n > 1.6 * len(R.enc(teach[i])) + 40:
                flags.append("long")
            if r.get("domain") == "math" and r.get("answer") is not None and not correct(text, r["answer"]):
                flags.append("wrong")
            res[i].append(dict(text=text, tokens=n, stop=stop, flags=flags, ok=not flags))
    with open(out, "w") as f:
        for i in keep:
            r = rows[i]
            f.write(json.dumps(dict(id=r["id"], domain=r.get("domain"), src=r["id"].rsplit("_", 1)[0], answer=r.get("answer"),
                                    messages=ctxs[i], teacher=teach[i], answers=res[i]), ensure_ascii=False) + "\n")
    n = len(keep); bad = sum(1 for i in keep if not res[i][0]["ok"])
    from collections import Counter
    c = Counter(fl for i in keep for fl in res[i][0]["flags"])
    print(json.dumps(dict(rows=n, first_answer_bad=bad, flags=dict(c))), flush=True)


if __name__ == "__main__":
    a = sys.argv
    g = lambda name, d: a[a.index(name) + 1] if name in a else d
    main(a[1], a[2], a[3], int(g("--max-rows", 10**9)), int(g("--samples", 0)), float(g("--temperature", 0.8)))
