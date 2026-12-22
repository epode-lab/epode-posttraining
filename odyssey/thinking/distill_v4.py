#!/usr/bin/env python3
"""distill_base.py OUT (RTX PRO 6000, 2026-12-18): self-distillation data for the Odyssey thinking model.

Round 1 showed the base merge in plain chat (no think block) beats the round-1 thinking SFT on MATH-500 / LogiQA / HumanEval:
its own chat reasoning is better than the factory-style solutions. So the thinking data now comes from the base model itself:
the base (served by vLLM as "odyssey") answers training problems in plain chat with a step-by-step instruction appended; correct,
clean, finished answers are split into reasoning (-> think block) and a final answer line. The training prompt drops the
instruction (context distillation), so the model learns to think on its own.

Problems (training splits only): MATH train, GSM8K train, AQuA (8k), CommonsenseQA train, LogiQA / LogiQA 2.0 (9k) / ReClor /
FOLIO train (13-gram filtered against the AGIEval LogiQA test), MBPP train + the synthetic-function set (tests executed).
K samples (temperature 0.7, top-p 0.95, repetition penalty 1.05); maths scored in the main thread (math_verify timeouts);
per problem up to 2 distinct correct samples, none longer than 1.6x the shortest correct one; logic sets need >= 3 of K correct.
Output rows: {src, q, think, answer}."""
import collections, glob, json, os, random, re, sys, time, urllib.request, concurrent.futures as cf
os.environ.update(HF_HOME="/opt/hf_home", HF_DATASETS_CACHE="/opt/hf_eval/datasets", HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
import pandas as pd
from datasets import load_dataset
from math_verify import parse, verify
import subprocess, tempfile
from tokenizers import Tokenizer
_e = open("/opt/think/eval_think.py").read(); MODE = "nothink"
exec(_e[_e.index("def answer_part"):_e.index("rnd = random.Random(0)")])          # boxed, math_ok, num_eq, mc_prompt, run_py ...
OUT = sys.argv[1]; K = int(os.environ.get("DS_K", "4"))
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
def enc(s): return tok.encode(s, add_special_tokens=False).ids
SUFFIX = {"math": "\n\nThink step by step, then put the final answer in \\boxed{}.",
          "num": "\n\nThink step by step, then put the final answer in \\boxed{}.",
          "mc": "\n\nThink step by step, then finish with \"The answer is (X)\", where X is the letter of the correct option.",
          "code": "\n\nFirst explain the approach briefly, then give the complete function in one ```python code block."}
THINK = os.environ.get("DS_THINK") == "1"       # round 3: sample the thinking model itself (prompt ends with <|think|>, no suffix)
TEXT_TAGS = os.environ.get("DS_TAGS") == "text"; END_TAG = "</think>" if TEXT_TAGS else "<|/think|>"
def pid(u, kind):
    if THINK and TEXT_TAGS: return [0, 4] + enc("\n" + u.strip()) + [5] + enc("\n<think>\n")
    if THINK: return [0, 4] + enc("\n" + u.strip()) + [5] + enc("\n") + [7] + enc("\n")
    return [0, 4] + enc("\n" + u.strip() + SUFFIX[kind]) + [5] + enc("\n")
rnd = random.Random(11); R = "/opt/newdata/build_20261216/raw"

probs = []   # (src, user_text, gold, kind)
for f in glob.glob(f"{R}/mathtrain/*/*.parquet"):
    for _, x in pd.read_parquet(f).iterrows():
        g = boxed(x["solution"])
        if g: probs.append(("ds_math", x["problem"], g, "math"))
for _, x in pd.read_parquet(f"{R}/gsm8k_train/0000.parquet").iterrows():
    probs.append(("ds_gsm8k", x["question"], x["answer"].split("####")[-1].strip(), "num"))
aq = pd.read_parquet(f"{R}/aqua/0000.parquet").sample(n=8000, random_state=5)
for _, x in aq.iterrows():
    opts = [re.sub(r"^(\(?[A-E]\)\s*)+", "", o.strip()).strip() for o in x["options"]]
    if len(opts) == 5 and all(opts) and x["correct"] in "ABCDE": probs.append(("ds_aqua", mc_prompt(x["question"], opts), x["correct"], "mc"))
for x in load_dataset("tau/commonsense_qa", split="train"):
    probs.append(("ds_csqa", mc_prompt(x["question"], x["choices"]["text"]), x["answerKey"], "mc"))
# logic sets (same construction and test-leak filter as rs_think_v2.py)
import ast
def opts_of(s):
    if hasattr(s, "tolist"): s = s.tolist()
    if isinstance(s, (list, tuple)): return [str(o).strip() for o in s]
    try: return [str(o).strip() for o in ast.literal_eval(str(s))]
    except Exception: return []
grams = set()
for t in (x["query"] for x in load_dataset("hails/agieval-logiqa-en", split="test")):
    w = re.findall(r"\w+", t.lower()); grams |= {" ".join(w[i:i + 13]) for i in range(max(0, len(w) - 12))}
def leak(t):
    w = re.findall(r"\w+", t.lower()); return any(" ".join(w[i:i + 13]) in grams for i in range(max(0, len(w) - 12)))
D = "/opt/think/dl"
for _, x in pd.read_parquet(f"{D}/lucasmccabe__logiqa/default/train/0000.parquet").iterrows():
    o = opts_of(x["options"])
    if len(o) == 4 and not leak(x["context"]): probs.append(("ds_logiqa", mc_prompt(x["context"].strip() + "\n\n" + x["query"].strip(), o), "ABCD"[int(x["correct_option"])], "mc"))
n = 0
for t in pd.read_parquet(f"{D}/datatune__LogiQA2.0/default/train/0000.parquet")["text"].sample(frac=1.0, random_state=1):
    try: j = json.loads(t)
    except Exception: continue
    o = opts_of(j.get("options", []))
    if len(o) != 4 or n >= 9000 or leak(j["text"]): continue
    probs.append(("ds_logiqa2", mc_prompt(j["text"].strip() + "\n\n" + j["question"].strip(), o), "ABCD"[int(j["answer"])], "mc")); n += 1
for _, x in pd.read_parquet(f"{D}/metaeval__reclor/default/train/0000.parquet").iterrows():
    o = opts_of(x["answers"])
    if len(o) == 4: probs.append(("ds_reclor", mc_prompt(x["context"].strip() + "\n\n" + x["question"].strip(), o), "ABCD"[int(x["label"])], "mc"))
for _, x in pd.read_parquet(f"{D}/tasksource__folio/default/train/0000.parquet").iterrows():
    q = "Premises:\n" + x["premises"].strip() + "\n\nBased only on the premises, is the following conclusion true, false, or uncertain?\nConclusion: " + x["conclusion"].strip()
    lab = {"True": "A", "False": "B", "Uncertain": "C"}.get(str(x["label"]))
    if lab: probs.append(("ds_folio", mc_prompt(q, ["True", "False", "Uncertain"]), lab, "mc"))
# code: MBPP train (tests) and the synthetic-function set (doctests from the factory's problem file)
for _, x in pd.read_parquet(glob.glob(f"{R}/mbpp_train/*.parquet")[0]).iterrows():
    probs.append(("ds_mbpp", x["text"] + " Your code should pass these tests:\n\n" + "\n".join(x["test_list"]), {"tests": list(x["test_list"])}, "code"))
seen = set()
for f in glob.glob("/opt/h200_run/rl/samples_*/synth_fn.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["name"] in seen or ">>>" not in r["prompt"]: continue
        seen.add(r["name"])
        probs.append(("ds_synth_fn", "Complete the following Python function.\n\n```python\n" + r["prompt"] + "```", {"doctest": True, "prompt": r["prompt"]}, "code"))
LOGIC = {"ds_logiqa", "ds_logiqa2", "ds_reclor", "ds_folio"}
SKIP = set(os.environ.get("DS_SKIP", "").split(","))
probs = [p for p in probs if p[0] not in SKIP]
if os.environ.get("DS_LIMIT"):        # 2026-12-18: cap the number of problems (shuffled first, so a uniform subset)
    _r = random.Random(21); _r.shuffle(probs); probs = probs[:int(os.environ["DS_LIMIT"])]
print("problems", collections.Counter(p[0] for p in probs), flush=True)
if os.environ.get("DS_DUMP"):          # 2026-12-18: write the problem list (for the teacher generator) and stop
    with open(os.environ["DS_DUMP"], "w") as f:
        for src, u, gold, kind in probs: f.write(json.dumps(dict(src=src, q=u, gold=gold, kind=kind), ensure_ascii=False) + "\n")
    print("DUMPED", len(probs)); sys.exit(0)

def gen(batch):
    body = dict(model="odyssey", prompt=[pid(u, kind) for _, u, _, kind in batch], n=K, max_tokens=2048, temperature=0.7, top_p=0.95,
                repetition_penalty=1.05, stop_token_ids=[9, 0], skip_special_tokens=False, seed=rnd.randrange(1 << 30))
    rq = urllib.request.Request("http://127.0.0.1:8399/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(rq, timeout=7200))["choices"]

def split(kind, t, gold):
    """-> (think, answer) for a correct, clean reply, else None."""
    if THINK:
        if t.count(END_TAG) != 1: return None
        th0, a0 = t.split(END_TAG); th0, a0 = th0.strip(), a0.strip()
        if "<|" in th0 or "<|" in a0 or "<think>" in th0 + a0 or len(th0) < 40 and kind != "code": return None
        r = split_plain(kind, th0 + "\n" + a0, gold)
        return (th0, a0) if r else None
    return split_plain(kind, t, gold)
def split_plain(kind, t, gold):
    t = t.strip()
    if "<|" in t or len(t) < 20: return None
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    if len(lines) > 2 and len(lines) != len(set(lines)): return None
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", t) if len(x.strip()) > 15]
    if s and collections.Counter(s).most_common(1)[0][1] >= 2: return None
    if kind in ("math", "num"):
        b = boxed(t)
        if b is None: return None
        ok = math_ok("\\boxed{" + b + "}", gold) if kind == "math" else num_eq(b.replace("\\$", "").replace("$", "").replace(",", "").strip(), gold)
        if not ok: return None
        i = t.rfind("\\boxed{"); j = t.rfind("\n", 0, i)
        th = t[:j].strip() if j > 0 else ""
        th = re.sub(r"\\boxed\{", "{", th)
        if len(th) < 40: return None
        return th, (f"The final answer is $\\boxed{{{b}}}$." if kind == "math" else f"The answer is {b.replace('$', '').strip()}.")
    if kind == "mc":
        m = list(re.finditer(r"answer is \(?([A-J])\)", t))
        if not m or m[-1].group(1) != gold: return None
        th = t[:m[-1].start()].strip().rstrip("Tt").strip()
        th = re.sub(r"(Therefore|Thus|So|Hence),?\s*$", "", th).strip()
        if len(th) < 40: return None
        return th, f"The answer is ({gold})."
    if kind == "code":
        blocks = list(re.finditer(r"```(?:python)?\n(.*?)```", t, re.S))
        if len(blocks) != 1: return None
        code = blocks[0].group(1)
        if gold.get("doctest"):
            if "def " not in code or ">>>" not in code: return None          # the doctests must be in the reply to be checked
            if not run_py(code + "\n\nimport doctest, sys\nsys.exit(1 if doctest.testmod().failed else 0)\n"): return None
        elif not run_py(code + "\n\n" + "\n".join(gold["tests"]) + "\n"): return None
        th = t[:blocks[0].start()].strip()
        return th, "```python\n" + code.rstrip() + "\n```"

out = open(OUT, "a"); stats = collections.Counter(); t0 = time.time(); rnd.shuffle(probs); B = 128
with cf.ThreadPoolExecutor(4) as ex:
    futs = [ex.submit(gen, probs[lo:lo + B]) for lo in range(0, len(probs), B)]
    for k, (lo, fu) in enumerate(zip(range(0, len(probs), B), futs)):
        batch = probs[lo:lo + B]; per = collections.defaultdict(list)
        for c in fu.result(): per[c["index"] // K].append(c)
        for i, (src, u, gold, kind) in enumerate(batch):
            good = []
            for c in per[i]:
                stats[src + " samples"] += 1
                if c["finish_reason"] != "stop": continue
                r = split(kind, c["text"], gold)
                if r: good.append(r); stats[src + " correct"] += 1
            if not good or (src in LOGIC and len(good) < 3): continue
            stats[src + " solved"] += 1; mn = min(len(g[0]) for g in good); seen_t = set(); kept = 0
            order = sorted(good, key=lambda g: len(g[0])) if os.environ.get("DS_SHORTEST") == "1" else sorted(good, key=lambda g: rnd.random())
            for th, ans in order[:int(os.environ.get("DS_KEEP", "2"))]:
                key = re.sub(r"\s+", " ", th)
                if kept >= 2 or key in seen_t or len(th) > 1.6 * mn + 200: continue
                seen_t.add(key); kept += 1
                out.write(json.dumps(dict(src=src, q=u, think=th, answer=ans), ensure_ascii=False) + "\n")
        out.flush()
        if k % 10 == 0: print(f"DS {min(len(probs), lo + B)}/{len(probs)} {round(time.time() - t0)} s", dict(stats), flush=True)
print("DS_DONE", json.dumps(dict(stats)), round(time.time() - t0), flush=True)
