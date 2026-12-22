#!/usr/bin/env python3
"""rl_build_rows3.py OUT_DIR N_ROWS RL_DIR [RL_DIR ...] (H200, 2026-12-16): training rows for RL round 3 from verified on-policy
samples (rl_sample.py / rl_sample3.py output: train splits and tasks written for this stage only). What is new against round 2:
 * several sample directories are merged per problem (the 2026-12-15 samples of the merged model and today's of the RL model);
 * maths answers are written in five closing formats and four question/answer scaffolds, chosen per document by a hash, so that the
   model keeps following whatever format a prompt shows (round 2 used one format and GSM-Plus strict matching fell from 28.5 to 3.1);
 * MATH-train solutions (boxed answers) and the function-writing tasks of fn_tasks.py are added; code documents are written both
   as 'docstring prompt + body' and, for MBPP, in the MBPP prompt format;
 * RL_EXTRA='file.jsonl:share,...' mixes in supervised documents (e.g. the program-verified reasoning corpus) at a token share.
Selection as before: only reward 1; per problem 1 + round(3 * (1 - p)) distinct samples (p = success rate; hard problems count
more), concise first, numeric solutions ordered by agreement of their intermediate results. Documents are drawn without repetition
until N_ROWS rows are full; if the pool is smaller it is repeated in a new order. Writes rows.u16, DATA_CARD.json, SAMPLES.md."""
import collections, hashlib, json, os, random, re, sys
import numpy as np
from tokenizers import Tokenizer
OUT, NR = sys.argv[1], int(sys.argv[2]); SRC = sys.argv[3:]; os.makedirs(OUT, exist_ok=True); MAXC = int(os.environ.get("RL_MAX_COPIES", "4"))
tok = Tokenizer.from_file(os.environ.get("RL_TOK", "/opt/fd1t/tok/bpe65536_r1.json")); rng = random.Random(20261216); docs = []; card = {"sources": {}, "max_copies": MAXC, "dirs": SRC}
def hv(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
def load(name, key):
    """problem key -> merged record (samples of all directories)"""
    d = {}
    for s in SRC:
        p = f"{s}/{name}.jsonl"
        if not os.path.exists(p): continue
        last = {}
        for l in open(p):
            try: r = json.loads(l)
            except ValueError: continue
            last[r["i"]] = r
        for r in last.values():
            k = key(r)
            if k in d: d[k]["samples"] = d[k]["samples"] + r["samples"]
            else: d[k] = r
    return list(d.values())
def consensus(texts):
    if len(texts) < 3: return texts
    sets = [set(x.replace(",", "") for x in re.findall(r"=\s*\$?(-?[0-9][0-9,]*\.?[0-9]*)", t)) for t in texts]
    def sim(i):
        v = [len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])) for j in range(len(texts)) if j != i]; return sum(v) / len(v)
    return [texts[i] for i in sorted(range(len(texts)), key=lambda i: (-round(sim(i), 2), len(texts[i])))]
def ncopies(ss): return min(MAXC, 1 + round(3 * (1 - sum(s["ok"] for s in ss) / len(ss))))
def maths_doc(q, t):
    """t ends with 'The answer is N.'; pick scaffold and closing format by hash"""
    m = re.search(r"The answer is (\$?-?[0-9][0-9,\.]*?)\.?$", t); body, n = t[:m.start()].rstrip(), m.group(1); u = hv(q + t); q = q.strip()
    if u < 0.50: return "f0", f"Q: {q}\nA: {body} The answer is {n}."
    if u < 0.66: return "f1", f"Question: {q}\nAnswer: {body}\n#### {n.replace('$', '')}"
    if u < 0.78: return "f2", f"Problem: {q}\nSolution: {body} Answer: {n}"
    if u < 0.90: return "f3", f"Q: {q}\nA: {body} So the final answer is $\\boxed{{{n.replace('$', '')}}}$."
    return "f4", f"{q}\n{body} The final answer is {n}."
fmt = collections.Counter()
for name in ("gsm8k_train", "gsm8k_hard", "metamath"):
    recs = load(name, lambda r: r["question"]); st = dict(problems=len(recs), solved=0, docs=0)
    for r in recs:
        good = []
        for s in r["samples"]:
            if not (s["ok"] and s.get("has_marker")): continue
            m = re.search(r"The answer is \$?-?[0-9][0-9,\.]*", s["text"])
            if m is None: continue
            t = s["text"][:m.end()].rstrip(".").strip() + "."
            if len(t) > 1200 or "\n\n" in t: continue
            good.append(t)
        if not good: continue
        st["solved"] += 1
        for t in consensus(sorted(set(good), key=len))[:ncopies(r["samples"])]:
            f, d = maths_doc(r["question"], t); fmt[f] += 1; docs.append(("maths", d)); st["docs"] += 1
    if recs: card["sources"][name] = st
for mname in ("math_train", "metamath_math"):
    recs = load(mname, lambda r: r["question"]); st = dict(problems=len(recs), solved=0, docs=0)
    for r in recs:
        good = sorted({s["text"].strip() for s in r["samples"] if s["ok"] and s.get("has_marker") and 60 < len(s["text"]) < 1500 and "\n\n\n" not in s["text"]}, key=len)
        if not good: continue
        st["solved"] += 1
        for t in good[:ncopies(r["samples"])]:
            u = hv(t); t2 = t if u < 0.6 else re.sub(r"Final Answer: The final answer is \$?(.+?)\$?\.?$", lambda m: f"The answer is $\\boxed{{{m.group(1)}}}$.", t)
            docs.append(("maths_hard", (f"Problem:\n{r['question']}\n\nSolution:\n{t2}" if u < 0.8 else f"Problem. {r['question']}\n\nSolution. {t2}"))); st["docs"] += 1
    if recs: card["sources"][mname] = st
recs = load("mbpp_train", lambda r: r["text"]); st = dict(problems=len(recs), solved=0, docs=0)
for r in recs:
    good = sorted({s["text"].strip("\n") for s in r["samples"] if s["ok"] and 20 < len(s["text"]) < 1500}, key=len)
    if not good: continue
    st["solved"] += 1; head = f"You are an expert Python programmer, and here is your task: {r['text']} Your code should pass these tests:\n\n" + "\n".join(r["test_list"]) + "\n[BEGIN]\n"
    for t in good[:ncopies(r["samples"])]: docs.append(("code", head + t + "\n[DONE]")); st["docs"] += 1
if recs: card["sources"]["mbpp_train"] = st
recs = load("synth_fn", lambda r: r["prompt"]); st = dict(problems=len(recs), solved=0, docs=0)
for r in recs:
    good = sorted({s["text"].rstrip() for s in r["samples"] if s["ok"] and 8 < len(s["text"]) < 900}, key=len)
    if not good: continue
    st["solved"] += 1
    for t in good[:ncopies(r["samples"])]: docs.append(("code_fn", r["prompt"] + t)); st["docs"] += 1
if recs: card["sources"]["synth_fn"] = st
if not docs: raise SystemExit("no documents")
if os.environ.get("RL_DOCS_OUT"):                    # also write the selected documents as a plain corpus (for a regular data chunk)
    with open(os.environ["RL_DOCS_OUT"], "w", encoding="utf-8") as _f:
        for _k, _d in docs: _f.write(json.dumps(dict(text=_d, src="rlv_" + _k), ensure_ascii=False) + "\n")
enc = {d: tok.encode(d, add_special_tokens=False).ids for d in {d for _, d in docs}}; W = 4097; need = NR * W; own = sum(len(v) + 1 for v in enc.values())
extra = []; card["extra"] = {}
for spec in filter(None, os.environ.get("RL_EXTRA", "").split(",")):
    f, sh = spec.rsplit(":", 1); goal = float(sh) * need; got = 0; texts = [json.loads(l)["text"] for l in open(f, encoding="utf-8")]; rng.shuffle(texts); n = 0
    for i in range(0, len(texts), 500):
        for e in tok.encode_batch(texts[i:i + 500], add_special_tokens=False):
            if e.ids and min(e.ids) >= 32 and len(e.ids) < 3800: extra.append(e.ids); got += len(e.ids) + 1; n += 1
            if got >= goal: break
        if got >= goal: break
    card["extra"][os.path.basename(f)] = dict(docs=n, tokens=got, share=float(sh))
rl_need = need - sum(len(x) + 1 for x in extra); stream_docs = []; ep = 0
while sum(len(x) + 1 for x in stream_docs) < rl_need:
    order = [enc[d] for d in sorted(enc)]; rng.shuffle(order); stream_docs += order; ep += 1
    if ep > 12: break
acc = 0; keep = []
for x in stream_docs:
    if acc >= rl_need: break
    keep.append(x); acc += len(x) + 1
alld = keep + extra; rng.shuffle(alld); stream = [t for d in alld for t in [0] + d]
while len(stream) < need: stream += stream[:need - len(stream)]
np.asarray(stream[:need], dtype=np.uint16).reshape(NR, W).tofile(f"{OUT}/rows.u16")
card.update(rows=NR, row_tokens=W, unique_rl_docs=len(enc), unique_rl_tokens=own, rl_passes=round(acc / max(own, 1), 2), kinds=dict(collections.Counter(k for k, _ in docs)), maths_formats=dict(fmt))
json.dump(card, open(f"{OUT}/DATA_CARD.json", "w"), indent=1)
with open(f"{OUT}/SAMPLES.md", "w") as f:
    for kind in sorted({k for k, _ in docs}):  # five samples per kind
        for k, d in rng.sample([x for x in docs if x[0] == kind], min(5, sum(1 for x in docs if x[0] == kind))): f.write(f"### {k}\n```\n{d}\n```\n\n")
print("RLROWS3", json.dumps(card), flush=True)
