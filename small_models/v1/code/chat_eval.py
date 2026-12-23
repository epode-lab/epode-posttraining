"""chat_eval.py MODEL_DIR OUT.json [--n-open 300] — chat-mode evaluation in the model's exact training format (chat_render).

Greedy decoding with the release generation path, stop on <|end|> (9) or <|eot|> (0).
  gsm8k   : GSM8K test (1,319), 0-shot chat, math_verify of the final answer (last \\boxed{}, else last number) vs gold
  math500 : MATH-500, 0-shot chat, math_verify (lenient; the headline MATH metric)
  open    : held-out open prompts (English + Chinese): natural-stop rate, loop rate, mean reply length; replies are saved
            for the pairwise judge (judge_pairwise.py)
Writes OUT.json (scores) and OUT.samples.jsonl (every prompt, reply, score).
"""
import json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from chat_render import Renderer

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None


def correct(pred_text, gold):
    from math_verify import parse, verify
    b = last_boxed(pred_text)
    if b is None:
        nums = NUM.findall(pred_text.replace("$", ""))
        b = nums[-1].replace(",", "").rstrip(".") if nums else None
    if b is None:
        return False
    try:
        return bool(verify(parse("$" + str(gold) + "$"), parse("$" + b + "$")))
    except Exception:
        return str(gold).strip() == b.strip()


def loops(text):
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 10]
    if lines and max(lines.count(l) for l in lines) >= 3:
        return True
    w = text.split()
    grams = [" ".join(w[i:i + 12]) for i in range(0, max(0, len(w) - 12))]
    return len(grams) > 0 and len(grams) - len(set(grams)) >= 3


@torch.no_grad()
def generate(model, R, prompts, max_new, bs, dev):
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]; seqs = [prompts[i] for i in idx]; T = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), T), R.EOT, dtype=torch.long); att = torch.zeros_like(ids)
        for r, x in enumerate(seqs):
            ids[r, T - len(x):] = torch.tensor(x); att[r, T - len(x):] = 1
        g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new, do_sample=False,
                           eos_token_id=R.stop_ids, pad_token_id=R.EOT)
        for r, i in enumerate(idx):
            new = g[r, T:].tolist()
            stop = any(t in R.stop_ids for t in new)
            cut = next((k for k, t in enumerate(new) if t in R.stop_ids), len(new))
            outs[i] = (R.tok.decode(new[:cut]), stop, cut)
    return outs


def main(model_dir, out, n_open):
    from transformers import AutoModelForCausalLM
    from datasets import load_dataset
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    R = Renderer(os.path.join(model_dir, "tokenizer.json"))
    res, samples = {}, []
    t0 = time.time()
    gs = load_dataset("openai/gsm8k", "main", split="test")
    pr = [R.prompt([{"role": "user", "content": r["question"]}]) for r in gs]
    o = generate(model, R, pr, 512, 128, dev)
    ok = [correct(t, r["answer"].split("####")[-1].strip()) for (t, _, _), r in zip(o, gs)]
    res["gsm8k_chat"] = round(100 * sum(ok) / len(ok), 2); res["gsm8k_stop"] = round(100 * sum(s for _, s, _ in o) / len(o), 2)
    samples += [dict(task="gsm8k", prompt=r["question"], reply=t, ok=k) for (t, _, _), r, k in zip(o, gs, ok)]
    m5 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    pr = [R.prompt([{"role": "user", "content": r["problem"]}]) for r in m5]
    o = generate(model, R, pr, 1024, 128, dev)
    ok = [correct(t, r["answer"]) for (t, _, _), r in zip(o, m5)]
    res["math500_chat"] = round(100 * sum(ok) / len(ok), 2)
    samples += [dict(task="math500", prompt=r["problem"], reply=t, ok=k) for (t, _, _), r, k in zip(o, m5, ok)]
    op = [json.loads(l) for l in open(os.environ.get("OPEN_PROMPTS", "/opt/posttrain_v1/data/eval/open_prompts.jsonl"))][:n_open]
    pr = [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in op]
    o = generate(model, R, pr, 1024, 128, dev)
    for lang in ("en", "zh", "all"):
        sel = [(x, r) for x, r in zip(o, op) if lang == "all" or r["lang"] == lang]
        if not sel:
            continue
        res[f"open_{lang}_stop"] = round(100 * sum(s for (_, s, _), _ in sel) / len(sel), 2)
        res[f"open_{lang}_loop"] = round(100 * sum(loops(t) for (t, _, _), _ in sel) / len(sel), 2)
        res[f"open_{lang}_len_tok"] = round(sum(n for (_, _, n), _ in sel) / len(sel), 1)
    samples += [dict(task="open", lang=r["lang"], prompt=r["prompt"], reply=t, stop=s, tokens=n) for (t, s, n), r in zip(o, op)]
    res["seconds"] = round(time.time() - t0); res["model"] = model_dir
    json.dump(res, open(out, "w"), indent=1)
    with open(out.replace(".json", "") + ".samples.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    a = sys.argv
    for attempt in range(5):                 # the GPU is shared: wait and retry when another job holds the memory
        try:
            main(a[1], a[2], int(a[a.index("--n-open") + 1]) if "--n-open" in a else 300); break
        except torch.OutOfMemoryError:
            print("out of memory, retry", attempt, flush=True); torch.cuda.empty_cache(); time.sleep(60 * (attempt + 1))
