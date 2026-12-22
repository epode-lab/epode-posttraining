#!/usr/bin/env python3
"""chat_eval_en.py CKPT OUT_JSON (A40, 2026-12-09): English chat evaluation of Saga-7B-Instruct and its chat LoRA, in the model's own
chat template (<|eot|> + <|role|>\\n{content}<|reserved_0|>\\n per message, then <|assistant|>\\n). Greedy decoding, stop on END (9),
EOT (0) or <|user|> (4).
  open   : 200 held-out English single-turn requests: 120 smoltalk smol-magpie-ultra TEST (no coding / maths categories), 80 oasst2
           VALIDATION English roots (both splits unused in training), up to 1,024 new tokens
  multi  : 60 smoltalk everyday-conversations TEST conversations, the user turns fed in order with the model's own replies (256 tokens each)
  ifeval : google/IFEval, 541 prompts, lm-eval 0.4.13 checker, up to 1,024 new tokens
  gsm8k  : 400 fixed GSM8K test problems as a chat turn, answer = last \\boxed{} or last number, up to 768 new tokens
Reported: natural stop %, loop % and 4-gram repetition (same definitions as stop_rep_test.py), reply length; IFEval prompt/instruction
strict and loose; GSM8K accuracy. All replies are saved for the pairwise judge."""
import collections, glob, json, os, random, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from lm_eval.tasks.ifeval import utils as U
ck, out = sys.argv[1], sys.argv[2]
PARTS = os.environ.get("PARTS", "open,multi,ifeval,gsm8k").split(",")
H = "/opt/hf_home/hub"
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
NL = enc("\n"); ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}
m = build(ck, "/opt/flag_eval/saga_kf7b65.json"); t0 = time.time()
LOCK = None
if os.environ.get("LANG_LOCK") == "1":   # 12-10: decode-time language lock (lang_lock.py) for prompts without CJK text
    from lang_lock import cjk_token_ids, needs_lock
    from transformers.generation.utils import GenerationMixin
    LOCK = cjk_token_ids("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json"); print("LANG_LOCK suppressing", len(LOCK), "tokens", flush=True)


def prompt_ids(msgs):
    ids = [EOT]
    for x in msgs: ids += [ROLE[x["role"]]] + enc("\n" + x["content"].strip()) + [END] + NL
    return ids + [ASSIST] + NL


@torch.no_grad()
def gen(prompts, n_new, bs=16):
    outs = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; P = [prompts[i] for i in idx]; L = max(len(x) for x in P)
        ids = torch.tensor([[0] * (L - len(x)) + x for x in P], device="cuda")
        am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in P], device="cuda")
        kw = {}
        if LOCK and all(needs_lock(tok.decode(x)) for x in P): kw["suppress_tokens"] = LOCK
        # the model's fast greedy path ignores suppress_tokens, so a locked batch goes through transformers' own generate
        G = (lambda **a: GenerationMixin.generate(m, **a)) if kw else m.generate
        o = G(input_ids=ids, attention_mask=am, max_new_tokens=n_new, do_sample=False, eos_token_id=[EOT, END, USER], pad_token_id=0, **kw)
        for j, i in enumerate(idx):
            g = o[j, L:].tolist(); k = next((k for k, t in enumerate(g) if t in (EOT, END, USER)), None)
            outs[i] = (tok.decode(g[:k] if k is not None else g).strip(), k is not None, k if k is not None else len(g))
    return outs


def rep_loop(t):
    w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    rep = 0.0 if len(g) < 5 else 1 - len(set(g)) / len(g)
    units = [u.strip() for u in re.split(r"[\n.!?]", t) if len(u.strip()) >= 12]
    loop = int(any(v >= 2 for v in collections.Counter(units).values()) or any(v >= 4 for v in collections.Counter(g).values()))
    return rep, loop


CJK = re.compile(r"[\u4e00-\u9fff]")


def summ(items):
    n = len(items); rl = [rep_loop(x["reply"]) for x in items]
    return dict(n=n, stop=round(100 * sum(x["stopped"] for x in items) / n, 1), loop=round(100 * sum(b for _, b in rl) / n, 1),
                rep4=round(100 * sum(a for a, _ in rl) / n, 2), mean_tokens=round(sum(x["n_tokens"] for x in items) / n),
                mean_chars=round(sum(len(x["reply"]) for x in items) / n),
                cjk_mix=round(100 * sum(1 for x in items if not CJK.search(str(x.get("prompt", ""))) and CJK.search(x["reply"])) / n, 1))   # 12-10: English answers with Chinese characters


R = {"ckpt": ck, "scores": {}, "items": {}}
rnd = random.Random(7)
if "open" in PARTS:
    S = glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data")[0]
    mg = [r for r in pq.read_table(glob.glob(f"{S}/smol-magpie-ultra/test-*.parquet")[0]).to_pylist() if r["category"] not in ("coding", "math")]
    rnd.shuffle(mg); P = [("magpie", r["messages"][0]["content"]) for r in mg[:120]]
    O = pq.read_table(glob.glob(f"{H}/datasets--OpenAssistant--oasst2/snapshots/*/data/validation-*.parquet")[0]).to_pylist()
    roots = [r for r in O if r["parent_id"] is None and r["lang"] == "en" and not r["deleted"] and r["review_result"]]
    rnd.shuffle(roots); P += [("oasst2", r["text"]) for r in roots[:80]]
    res = gen([prompt_ids([{"role": "user", "content": p}]) for _, p in P], 1024)
    it = [dict(src=s, prompt=p, reply=r, stopped=st, n_tokens=n) for (s, p), (r, st, n) in zip(P, res)]
    R["items"]["open"] = it; R["scores"]["open"] = summ(it); print("OPEN", R["scores"]["open"], round(time.time() - t0), "s", flush=True)
if "multi" in PARTS:
    S = glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data")[0]
    ev = pq.read_table(glob.glob(f"{S}/everyday-conversations/test-*.parquet")[0]).to_pylist(); rnd.shuffle(ev); ev = ev[:60]
    convs = [[] for _ in ev]; users = [[x["content"] for x in r["messages"] if x["role"] == "user"][:4] for r in ev]; flat = []
    for t in range(max(len(u) for u in users)):
        act = [i for i, u in enumerate(users) if t < len(u)]
        for i in act: convs[i].append({"role": "user", "content": users[i][t]})
        res = gen([prompt_ids(convs[i]) for i in act], 256)
        for i, (r, st, n) in zip(act, res):
            convs[i].append({"role": "assistant", "content": r}); flat.append(dict(conv=i, turn=t, prompt=users[i][t], reply=r, stopped=st, n_tokens=n))
    R["items"]["multi"] = dict(conversations=convs, turns=flat); R["scores"]["multi"] = summ(flat)
    print("MULTI", R["scores"]["multi"], round(time.time() - t0), "s", flush=True)
if "ifeval" in PARTS:
    ds = [json.loads(l) for l in open(hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset"))]
    res = gen([prompt_ids([{"role": "user", "content": d["prompt"]}]) for d in ds], 1024)
    agg = {k: [] for k in ("prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc")}; it = []
    for d, (r, st, n) in zip(ds, res):
        s = U.process_results(d, [r])
        for k in agg:
            v = s[k]; agg[k] += v if isinstance(v, list) else [v]
        it.append(dict(key=d["key"], prompt=d["prompt"], reply=r, stopped=st, n_tokens=n, strict=s["prompt_level_strict_acc"]))
    sc = {k: round(100 * sum(v) / len(v), 2) for k, v in agg.items()}; sc.update({k: v for k, v in summ(it).items() if k in ("stop", "loop", "cjk_mix")})
    R["items"]["ifeval"] = it; R["scores"]["ifeval"] = sc; print("IFEVAL", sc, round(time.time() - t0), "s", flush=True)
if "gsm8k" in PARTS:
    g = pq.read_table(glob.glob(f"{H}/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")[0]).to_pylist()
    random.Random(11).shuffle(g); g = g[:400]
    res = gen([prompt_ids([{"role": "user", "content": r["question"]}]) for r in g], 768)
    it, ok = [], 0
    for r, (rep, st, n) in zip(g, res):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        b = re.findall(r"\\boxed\{([^{}]*)\}", rep); nums = re.findall(r"-?\d[\d,]*\.?\d*", (b[-1] if b else rep))
        pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
        c = pred != "" and abs(float(pred) - float(gold)) < 1e-6 if re.fullmatch(r"-?\d+(\.\d+)?", pred or "x") else False
        ok += c; it.append(dict(q=r["question"], reply=rep, pred=pred, gold=gold, correct=bool(c), stopped=st))
    R["items"]["gsm8k"] = it; R["scores"]["gsm8k"] = dict(n=len(it), acc=round(100 * ok / len(it), 2), stop=round(100 * sum(x["stopped"] for x in it) / len(it), 1))
    print("GSM8K", R["scores"]["gsm8k"], round(time.time() - t0), "s", flush=True)
R["seconds"] = round(time.time() - t0)
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
print("CHAT_EVAL", json.dumps(R["scores"]), flush=True)
