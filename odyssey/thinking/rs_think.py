#!/usr/bin/env python3
"""rs_think.py (RTX PRO 6000, 2026-12-18): rejection sampling with the thinking model (expert iteration, round 2 data).

For every training problem: K samples in think mode (temperature 0.8, top-p 0.95) from the local vLLM server; keep samples whose
final answer is correct, whose think block is closed, that hit no token limit and repeat no line or sentence; per problem keep up
to 2 distinct correct samples, dropping any longer than 1.6x the shortest correct one (no over-long thinking).
Problems (training splits only): MATH train, GSM8K train, AQuA-RAT (subset), CommonsenseQA train, MathQA train (subset),
MMLU auxiliary train (ARC / OBQA / RACE ... subset). Output: one JSON line per kept sample {src, q, think, answer}."""
import collections, glob, json, os, random, re, sys, time, urllib.request, concurrent.futures as cf
os.environ.update(HF_HOME="/opt/hf_home", HF_DATASETS_CACHE="/opt/hf_eval/datasets", HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
import pandas as pd
from datasets import load_dataset
OUT = sys.argv[1]; K = int(os.environ.get("RS_K", "4"))
from math_verify import parse, verify
import subprocess, tempfile
_e = open("/opt/think/eval_think.py").read(); MODE = "think"
exec(_e[_e.index("def answer_part"):_e.index("rnd = random.Random(0)")])   # scoring helpers of eval_think.py
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
def enc(s): return tok.encode(s, add_special_tokens=False).ids
def pid(u): return [0, 4] + enc("\n" + u.strip()) + [5] + enc("\n") + [7] + enc("\n")
rnd = random.Random(7); R = "/opt/newdata/build_20261216/raw"

probs = []   # (src, user_text, gold, kind)
for f in glob.glob(f"{R}/mathtrain/*/*.parquet"):
    for _, x in pd.read_parquet(f).iterrows():
        i = x["solution"].rfind("\\boxed{")
        if i < 0: continue
        j, d = i + 7, 1
        while j < len(x["solution"]) and d: d += {"{": 1, "}": -1}.get(x["solution"][j], 0); j += 1
        probs.append(("rs_math", x["problem"], x["solution"][i + 7:j - 1], "math"))
for _, x in pd.read_parquet(f"{R}/gsm8k_train/0000.parquet").iterrows():
    probs.append(("rs_gsm8k", x["question"], x["answer"].split("####")[-1].strip(), "num"))
aq = pd.read_parquet(f"{R}/aqua/0000.parquet").sample(n=8000, random_state=3)
for _, x in aq.iterrows():
    opts = [re.sub(r"^(\(?[A-E]\)\s*)+", "", o.strip()).strip() for o in x["options"]]
    if len(opts) == 5 and all(opts) and x["correct"] in "ABCDE": probs.append(("rs_aqua", mc_prompt(x["question"], opts), x["correct"], "mc"))
for x in load_dataset("tau/commonsense_qa", split="train"):
    probs.append(("rs_csqa", mc_prompt(x["question"], x["choices"]["text"]), x["answerKey"], "mc"))
try:
    mq = list(load_dataset("regisss/math_qa", split="train")); rnd.shuffle(mq); n = 0
    for x in mq:
        if n >= 6000: break
        opts = re.findall(r"[a-e] \) ([^,]*(?:,(?! [a-e] \))[^,]*)*)", x["options"])
        if len(opts) != 5: continue
        probs.append(("rs_mathqa", mc_prompt(x["Problem"], [o.strip() for o in opts]), x["correct"].upper(), "mc")); n += 1
except Exception as e: print("mathqa skipped", repr(e)[:200])
try:
    aux = list(load_dataset("cais/mmlu", "auxiliary_train", split="train")); rnd.shuffle(aux); n = 0
    for x in aux:
        x = x.get("train", x)
        if n >= 8000: break
        if len(x["question"]) > 1500 or len(x["choices"]) != 4: continue
        probs.append(("rs_mmlu_aux", mc_prompt(x["question"], x["choices"]), "ABCD"[x["answer"]], "mc")); n += 1
except Exception as e: print("mmlu aux skipped", repr(e)[:200])
print("problems", collections.Counter(p[0] for p in probs), flush=True)

def gen(batch):
    body = dict(model="odyssey", prompt=[pid(u) for _, u, _, _ in batch], n=K, max_tokens=2048, temperature=0.8, top_p=0.95, repetition_penalty=1.05,
                stop_token_ids=[9, 0], skip_special_tokens=False, seed=rnd.randrange(1 << 30))
    rq = urllib.request.Request("http://127.0.0.1:8399/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(rq, timeout=7200))["choices"]
def correct(kind, ans, gold):
    if kind == "num":
        a = re.search(r"answer is \$?(-?[\d,]*\.?\d+)", ans); return bool(a) and num_eq(a.group(1), gold)
    if kind == "math": return boxed(ans) is not None and math_ok(ans, gold)
    m = re.search(r"answer is \(([A-J])\)", ans); return bool(m) and m.group(1) == gold
def clean(th):
    lines = [l.strip() for l in th.split("\n") if l.strip()]
    if len(lines) > 2 and len(lines) != len(set(lines)): return False
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", th) if len(x.strip()) > 15]
    return not s or collections.Counter(s).most_common(1)[0][1] < 2

out = open(OUT, "a"); stats = collections.Counter(); t0 = time.time()
rnd.shuffle(probs); B = 128
def work(lo):
    batch = probs[lo:lo + B]; ch = gen(batch); per = collections.defaultdict(list)
    for c in ch: per[c["index"] // K].append(c)
    rows = []
    for i, (src, u, gold, kind) in enumerate(batch):
        good = []
        for c in per[i]:
            t = c["text"]; stats[src + " samples"] += 1
            if c["finish_reason"] != "stop" or t.count("<|/think|>") != 1: continue
            th, ans = t.split("<|/think|>"); th = th.strip(); ans = ans.strip()
            if "<|" in ans or not correct(kind, ans, gold): continue
            stats[src + " correct"] += 1
            if clean(th) and len(th) >= 20: good.append((th, ans))
        if good:
            stats[src + " solved"] += 1
            mn = min(len(g[0]) for g in good); seen = set(); kept = 0
            for th, ans in sorted(good, key=lambda g: rnd.random()):
                key = re.sub(r"\s+", " ", th)
                if kept >= 2 or key in seen or len(th) > 1.6 * mn + 200: continue
                seen.add(key); kept += 1; rows.append(dict(src=src, q=u, think=th, answer=ans))
    return rows
with cf.ThreadPoolExecutor(4) as ex:
    for k, rows in enumerate(ex.map(work, range(0, len(probs), B))):
        for r in rows: out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()
        if k % 10 == 0: print(f"RS {min(len(probs), (k + 1) * B)}/{len(probs)} {round(time.time() - t0)} s", dict(stats), flush=True)
print("RS_DONE", json.dumps(dict(stats)), round(time.time() - t0), flush=True)
