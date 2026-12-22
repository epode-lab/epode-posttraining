#!/usr/bin/env python3
"""rl_build_rows.py RL_DIR OUT_DIR (H200, 2026-12-16): turn verified on-policy samples (rl_sample.py output, train splits only) into
training rows for the reward-weighted fine-tune of Odyssey. Same row format as /opt/fd1t/fmt_v4_1/rows.u16: one uint16 token stream,
documents separated by token 0, cut into rows of 4097 tokens; the trainer's format hook (FMT_ROWS / FMT_EVERY) swaps them in.
Selection (expert iteration with a difficulty weight): only samples whose reward is 1; per problem up to 1 + round(3 * (1 - p)) distinct
samples where p is the problem's success rate (hard problems count more); among correct samples the concise ones first (a maths sample
must state "The answer is N"), and among those the ones whose intermediate results agree most with the other correct samples; exact duplicates dropped. Documents are written in the prompts' own formats so no new output style enters:
maths "Q: ...\\nA: ... The answer is N." (gsm8k_cot), code the MBPP prompt with [BEGIN] ... [DONE].
RL_EPOCHS shuffled passes are concatenated (different row cuts per pass). Writes rows.u16, DATA_CARD.json, SAMPLES.md."""
import glob, json, os, random, re, sys
import numpy as np
from tokenizers import Tokenizer
SRC, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
TOK = os.environ.get("RL_TOK", "/opt/fd1t/tok/bpe65536_r1.json"); EPOCHS = int(os.environ.get("RL_EPOCHS", "4")); MAXC = int(os.environ.get("RL_MAX_COPIES", "4"))
tok = Tokenizer.from_file(TOK); rng = random.Random(20261216); docs = []; card = {"sources": {}, "epochs": EPOCHS, "max_copies": MAXC}


def latest(path):
    """one record per problem index (a file can hold a problem twice after a restart: the last one wins)"""
    d = {}
    for l in open(path):
        try: r = json.loads(l)
        except ValueError: continue
        d[r["i"]] = r
    return list(d.values())


def consensus(texts):
    """order correct solutions by agreement with the other correct solutions of the same problem: a right final answer can come from
    a wrong derivation, and such a sample shares few intermediate results (the numbers after '=') with the rest. Ties: shorter first."""
    if len(texts) < 3: return texts
    sets = [set(x.replace(",", "") for x in re.findall(r"=\s*\$?(-?[0-9][0-9,]*\.?[0-9]*)", t)) for t in texts]
    def sim(i):
        v = [len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])) for j in range(len(texts)) if j != i]
        return sum(v) / len(v)
    return [texts[i] for i in sorted(range(len(texts)), key=lambda i: (-round(sim(i), 2), len(texts[i])))]


for name in ("gsm8k_train", "gsm8k_hard", "metamath"):
    p = f"{SRC}/{name}.jsonl"
    if not os.path.exists(p): continue
    recs = latest(p); st = dict(problems=len(recs), solved=0, docs=0, samples=0, correct=0)
    for r in recs:
        ss = r["samples"]; st["samples"] += len(ss); good = []
        for s in ss:
            if not (s["ok"] and s["has_marker"]): continue
            m = re.search(r"The answer is \$?-?[0-9][0-9,\.]*", s["text"])
            if m is None: continue
            t = s["text"][:m.end()].rstrip(".").strip() + "."
            if len(t) > 1200 or "\n\n" in t: continue
            good.append(t)
        st["correct"] += sum(s["ok"] for s in ss)
        if not good: continue
        st["solved"] += 1; pr = sum(s["ok"] for s in ss) / len(ss); n = min(MAXC, 1 + round(3 * (1 - pr)))
        for t in consensus(sorted(set(good), key=len))[:n]:
            docs.append(("maths", f"Q: {r['question'].strip()}\nA: {t}")); st["docs"] += 1
    card["sources"][name] = st
p = f"{SRC}/mbpp_train.jsonl"
if os.path.exists(p):
    recs = latest(p); st = dict(problems=len(recs), solved=0, docs=0, samples=0, correct=0)
    for r in recs:
        ss = r["samples"]; st["samples"] += len(ss); st["correct"] += sum(s["ok"] for s in ss)
        good = sorted({s["text"].strip("\n") for s in ss if s["ok"] and 20 < len(s["text"]) < 1500}, key=len)
        if not good: continue
        st["solved"] += 1; pr = sum(s["ok"] for s in ss) / len(ss); n = min(MAXC, 1 + round(3 * (1 - pr)))
        head = f"You are an expert Python programmer, and here is your task: {r['text']} Your code should pass these tests:\n\n" + "\n".join(r["test_list"]) + "\n[BEGIN]\n"
        for t in good[:n]:
            docs.append(("code", head + t + "\n[DONE]")); st["docs"] += 1
    card["sources"]["mbpp_train"] = st
if not docs: raise SystemExit("no documents")
enc = {}; 
for kind, d in docs:
    if d not in enc: enc[d] = tok.encode(d, add_special_tokens=False).ids
stream = []
for e in range(EPOCHS):
    order = list(range(len(docs))); rng.shuffle(order)
    for i in order: stream.append(0); stream.extend(enc[docs[i][1]])
W = 4097; n = len(stream) // W; rows = np.asarray(stream[:n * W], dtype=np.uint16).reshape(n, W); rows.tofile(f"{OUT}/rows.u16")
card.update(docs=len(docs), unique_docs=len(enc), tokens_per_epoch=sum(len(enc[d]) + 1 for _, d in docs), rows=n, row_tokens=W,
            kinds={k: sum(1 for kk, _ in docs if kk == k) for k in ("maths", "code")})
json.dump(card, open(f"{OUT}/DATA_CARD.json", "w"), indent=1)
with open(f"{OUT}/SAMPLES.md", "w") as f:
    for kind, d in rng.sample(docs, min(30, len(docs))): f.write(f"### {kind}\n```\n{d}\n```\n\n")
print("RLROWS", json.dumps(card), flush=True)
