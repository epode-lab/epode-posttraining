#!/usr/bin/env python3
"""build_think_data.py (RTX PRO 6000, 2026-12-18): SFT rows for the Odyssey 15B thinking model.

Format (the pretraining chat format plus the two think tokens, which pretraining never used):
  <|eot|><|user|>\n{question}<|assistant|>\n<|think|>\n{reasoning}\n<|/think|>\n{answer}<|reserved_0|>
Only the assistant part (from <|think|> to the end token) is trained.

Sources
* On-policy verified solutions from the sampling factory (/opt/h200_run/rl/samples_*): the model's own correct solutions to
  GSM8K / MATH / MetaMath / MBPP / synthetic-function training problems. Filters: question solved by >= 2 of its k samples (fewer
  lucky guesses), no repeated lines or sentences, length bounds, the gold number present in the GSM-style reasoning, MetaMath
  inverse questions ("unknown variable X") dropped. At most 2 distinct solutions per question (3 for MATH).
* Human-written rationales: GSM8K train solutions, MATH train solutions, AQuA-RAT rationales (subset, cleaned), ECQA explanations,
  OpenBookQA facts.
* Chat retention: conversations from the pretraining chat chunks, with an empty think block (the model keeps its plain chat).
Writes {"ids", "mask", "src"} JSON lines (shuffled) and a per-source token report."""
import collections, glob, json, random, re, sys
import pandas as pd
from tokenizers import Tokenizer

OUT = sys.argv[1]; CHAT = sys.argv[2] if len(sys.argv) > 2 else None
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); random.seed(1218)
EOT, USER, ASSIST, THINK, ETHINK, END = 0, 4, 5, 7, 8, 9
def enc(s): return tok.encode(s, add_special_tokens=False).ids

def row(turns, src):
    """turns: list of (user_text, think_text or None, answer_text). Multi-turn: earlier assistant turns are trained too."""
    ids, mask = [EOT], [0]
    for u, th, a in turns:
        p = [USER] + enc("\n" + u.strip()) + [ASSIST] + enc("\n"); ids += p; mask += [0] * len(p)
        body = [THINK] + enc("\n" + (th.strip() + "\n" if th else "")) + [ETHINK] + enc("\n" + a.strip()) + [END]
        ids += body; mask += [1] * len(body)
    return {"ids": ids, "mask": mask, "src": src}

def bad_text(t):
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    if len(lines) != len(set(lines)) and len(lines) > 2: return True
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.strip()) > 15]
    c = collections.Counter(sents)
    return bool(c) and c.most_common(1)[0][1] >= 2
FINAL_RE = re.compile(r"\s*(Final Answer:.*|The final answer is.*|The answer is.*|####.*)$", re.S)
def strip_final(t): return FINAL_RE.sub("", t).strip()
def gnum(g):
    if isinstance(g, float) and g == int(g): return str(int(g))
    g = str(g).strip(); return g[:-2] if g.endswith(".0") else g
def num_in(g, t):
    g = gnum(g).replace(",", "")
    return g in t.replace(",", "")

rows, rep = [], collections.Counter()
def add(r):
    rows.append(r); rep[r["src"] + " rows"] += 1; rep[r["src"] + " tok"] += len(r["ids"]); rep[r["src"] + " trained"] += sum(r["mask"])

# ---------------------------------------------------------------- on-policy verified solutions
best = collections.defaultdict(lambda: {"meta": None, "ok": {}, "n": 0, "k": 0})
for f in glob.glob("/opt/h200_run/rl/samples_*/*.jsonl"):
    task = f.split("/")[-1][:-6]
    if task not in ("gsm8k_train", "math_train", "metamath_math", "metamath", "mbpp_train", "synth_fn"): continue
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        key = (task, r.get("question") or r.get("text") or r.get("prompt"))
        b = best[key]; b["meta"] = r; ss = r.get("samples", [])
        b["n"] += sum(1 for s in ss if s.get("ok")); b["k"] += len(ss)
        for s in ss:
            if s.get("ok"):
                t = s["text"].replace("\r\n", "\n").replace("\t", "    ").rstrip()
                if task != "synth_fn": t = t.strip()     # function bodies keep the first line's indentation
                b["ok"].setdefault(re.sub(r"\s+", " ", t), t)
for (task, q), b in best.items():
    if b["n"] < (3 if task.startswith("metamath") else 2) or not q: continue
    r = b["meta"]; sols = list(b["ok"].values()); random.shuffle(sols)
    cap = 3 if task == "math_train" else 2; kept = 0
    for t in sols:
        if kept >= cap: break
        if task in ("gsm8k_train", "metamath", "math_train", "metamath_math"):
            if task.startswith("metamath") and ("unknown variable" in q or "FOBAR" in str(r.get("type")) or "_SV" in str(r.get("type"))): break
            th = strip_final(t)
            if not (40 <= len(th) <= 3500) or bad_text(th): continue
            if task in ("gsm8k_train", "metamath"):
                if not num_in(r["gold"], th): continue
                ans = f"The answer is {gnum(r['gold'])}."
            else:
                th = re.sub(r"\\boxed\{", "{", th) if th.count("\\boxed") else th
                ans = f"The final answer is $\\boxed{{{r['gold']}}}$."
            add(row([(q, th, ans)], "op_" + task)); kept += 1
        elif task == "mbpp_train":
            if len(t) > 2500 or bad_text(t): continue
            u = f"{r['text']} Your code should pass these tests:\n\n" + "\n".join(r["test_list"])
            add(row([(u, None, "```python\n" + t + "\n```")], "op_mbpp")); kept += 1
        elif task == "synth_fn":
            if len(t) > 2500: continue
            u = "Complete the following Python function.\n\n```python\n" + r["prompt"] + "```"
            add(row([(u, None, "```python\n" + r["prompt"] + t + "\n```")], "op_synth_fn")); kept += 1

# ---------------------------------------------------------------- human-written rationales
R = "/opt/newdata/build_20261216/raw"
for _, x in pd.read_parquet(f"{R}/gsm8k_train/0000.parquet").iterrows():
    sol, gold = x["answer"].split("####"); sol = re.sub(r"<<[^>]*>>", "", sol).strip(); gold = gold.strip()
    add(row([(x["question"], sol, f"The answer is {gold}.")], "hu_gsm8k"))
def last_boxed(s):
    i = s.rfind("\\boxed{");
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None
for f in glob.glob(f"{R}/mathtrain/*/*.parquet"):
    for _, x in pd.read_parquet(f).iterrows():
        g = last_boxed(x["solution"])
        if g is None or len(x["solution"]) > 3500: continue
        th = x["solution"].replace("\\boxed{" + g + "}", g)
        add(row([(x["problem"], th, f"The final answer is $\\boxed{{{g}}}$.")], "hu_math"))
aq = pd.read_parquet(f"{R}/aqua/0000.parquet").sample(frac=1.0, random_state=0); n = 0
for _, x in aq.iterrows():
    if n >= 15000: break
    ra = x["rationale"].strip(); ra = re.sub(r"\s*(The answer is|Answer[: ]|ANSWER[: ]|Ans[: .]|Correct answer).*$", "", ra, flags=re.S | re.I).strip()
    if not (60 <= len(ra) <= 1500) or bad_text(ra) or not re.search(r"\d", ra): continue
    opts = [re.sub(r"^(\(?[A-E]\)\s*)+", "", o.strip()).strip() for o in x["options"]]
    letter = x["correct"]
    if len(opts) != 5 or letter not in "ABCDE" or not all(opts): continue
    u = x["question"].strip() + "\n\nAnswer choices:\n" + "\n".join(f"({c}) {o}" for c, o in zip("ABCDE", opts))
    add(row([(u, ra, f"The answer is ({letter}) {opts['ABCDE'.index(letter)]}.")], "hu_aqua")); n += 1
for _, x in pd.read_parquet(f"{R}/ecqa_train/0000.parquet").iterrows():
    ops = [x[f"q_op{i}"] for i in range(1, 6)]
    if x["q_ans"] not in ops or not x["taskA_pos"]: continue
    L = "ABCDE"[ops.index(x["q_ans"])]
    u = x["q_text"].strip() + "\n\nAnswer choices:\n" + "\n".join(f"({c}) {o}" for c, o in zip("ABCDE", ops))
    add(row([(u, x["taskA_pos"].strip(), f"The answer is ({L}) {x['q_ans']}.")], "hu_ecqa"))
for _, x in pd.read_parquet(f"{R}/obqa_add/0000.parquet").iterrows():
    if x["humanScore"] < 1.0: continue
    t, lab = list(x["choices"]["text"]), list(x["choices"]["label"]); L = x["answerKey"]
    u = x["question_stem"].strip() + "\n\nAnswer choices:\n" + "\n".join(f"({c}) {o}" for c, o in zip(lab, t))
    th = x["fact1"].strip().rstrip(".").capitalize() + ". " + f"So the option that fits is: {t[lab.index(L)]}."
    add(row([(u, th, f"The answer is ({L}) {t[lab.index(L)]}.")], "hu_obqa"))

# ---------------------------------------------------------------- chat retention (empty think)
if CHAT:
    cr = [json.loads(l) for l in open(CHAT)]; random.shuffle(cr)
    budget = int(0.18 * sum(len(r["ids"]) for r in rows)); used = 0
    for c in cr:
        if used >= budget: break
        tr = c["turns"]; turns = [(tr[i][1], None, tr[i + 1][1]) for i in range(0, len(tr) - 1, 2)]
        r = row(turns, "chat"); used += len(r["ids"]); add(r)

random.shuffle(rows)
rows = [r for r in rows if len(r["ids"]) <= 4096]
with open(OUT, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
tot = sum(len(r["ids"]) for r in rows)
for k in sorted(rep): print("REPORT", k, rep[k])
print("TOTAL rows", len(rows), "tokens", tot)
