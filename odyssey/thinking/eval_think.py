#!/usr/bin/env python3
"""eval_think.py (RTX PRO 6000, 2026-12-18): generative reasoning evaluation of the Odyssey thinking model through the local vLLM
server (127.0.0.1:8399, model name "odyssey"), zero-shot, greedy.

Modes: think   = prompt ends with "<|assistant|>\n<|think|>\n"; the answer is read after <|/think|> (or the last 400 characters
                 when the model never closes its thinking).
       nothink = prompt ends with "<|assistant|>\n"; the whole reply is the answer (baseline for the base checkpoint).
Tasks: gsm8k (1319), math500 (500, math_verify), gsm_plus (1200 sampled), aime25 (30), logiqa_en (651), mmlu (1200 sampled),
       csqa (1221 validation), humaneval (164, executed), mbpp (500 test, executed).
Also reports the share of replies cut at the token limit, mean reply tokens, and saves every reply."""
import json, os, random, re, subprocess, sys, tempfile, time, urllib.request, concurrent.futures as cf
os.environ.update(HF_HOME="/opt/hf_home", HF_DATASETS_CACHE="/opt/hf_eval/datasets", HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
from datasets import load_dataset
from tokenizers import Tokenizer
from math_verify import parse, verify

OUT, MODE = sys.argv[1], sys.argv[2]; TASKS = sys.argv[3].split(",") if len(sys.argv) > 3 else None
MAXTOK = int(os.environ.get("EV_MAXTOK", "3072")); EVK = int(os.environ.get("EV_K", "1"))   # EV_K > 1: maj@K and pass@K
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
def enc(s): return tok.encode(s, add_special_tokens=False).ids
TEXT_TAGS = os.environ.get("EV_TAGS") == "text"
END_TAG = "</think>" if TEXT_TAGS else "<|/think|>"
def prompt_ids(u):
    p = [0, 4] + enc("\n" + u.strip()) + [5] + enc("\n")
    if MODE != "think": return p
    return p[:-len(enc("\n"))] + enc("\n<think>\n") if TEXT_TAGS else p + [7] + enc("\n")

def generate(prompts):
    """prompts: list of token-id lists -> list of (text, finish_reason, n_tokens), batched requests of 256."""
    out = [None] * len(prompts)
    def call(lo):
        body = dict(model="odyssey", prompt=prompts[lo:lo + 256], max_tokens=MAXTOK, n=EVK, temperature=float(os.environ.get("EV_TEMP", "0.7" if EVK > 1 else "0")),
                    top_p=float(os.environ.get("EV_TOPP", "1")), repetition_penalty=float(os.environ.get("EV_REP", "1")),
                    seed=1234, stop_token_ids=[9, 0], skip_special_tokens=False)
        rq = urllib.request.Request("http://127.0.0.1:8399/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(rq, timeout=7200))
        for c in r["choices"]:
            i = lo + c["index"] // EVK
            if EVK == 1: out[i] = (c["text"], c["finish_reason"], None)
            else: out[i] = (out[i] or []) + [(c["text"], c["finish_reason"], None)]
    with cf.ThreadPoolExecutor(8) as ex: list(ex.map(call, range(0, len(prompts), 256)))
    if EVK > 1: return [[(t, f, len(enc(t))) for t, f, _ in o] for o in out]
    return [(t, f, len(enc(t))) for t, f, _ in out]

def answer_part(t):
    if MODE != "think": return t
    i = t.find(END_TAG)
    return t[i + len(END_TAG):] if i >= 0 else t[-400:]
def last_num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None
def num_eq(a, g):
    try: return abs(float(a) - float(str(g).replace(",", ""))) < 1e-6
    except Exception: return False
def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None
def math_ok(ans, gold):
    b = boxed(ans)
    cand = "$" + b + "$" if b is not None else ans
    if len(cand) > 300 or re.search(r"\^\s*\{?\s*\d{3,}|!\s*!|\^\s*\{[^}]*\^", cand): return False    # pathological for sympy
    try: return bool(verify(parse("$" + str(gold) + "$"), parse(cand)))       # default timeouts: call from the main thread only
    except Exception: return False
def mc_letter(ans, letters):
    m = re.search(r"answer is \(?([A-J])\)?", ans) or re.search(r"\(([A-J])\)", ans) or re.search(r"\b([A-J])\b", ans)
    return m.group(1) if m and m.group(1) in letters else None
def mc_prompt(q, opts): return q.strip() + "\n\nAnswer choices:\n" + "\n".join(f"({'ABCDEFGHIJ'[i]}) {o}" for i, o in enumerate(opts))
def code_of(ans):
    m = re.findall(r"```(?:python)?\n(.*?)```", ans, re.S)
    return m[0] if m else ans
def run_py(src, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/opt/tmp") as f: f.write(src); p = f.name
    try: return subprocess.run([sys.executable, "-I", p], capture_output=True, timeout=timeout).returncode == 0
    except Exception: return False
    finally: os.unlink(p)

rnd = random.Random(0); LEVELS = {}; import collections
def items(task):
    if task == "gsm8k":
        return [(x["question"], x["answer"].split("####")[-1].strip()) for x in load_dataset("openai/gsm8k", "main", split="test")]
    if task == "gsm_plus":
        d = [x for x in load_dataset("qintongli/GSM-Plus", split="test") if x["answer"] not in (None, "None", "")]
        return [(x["question"], x["answer"]) for x in rnd.sample(d, 1200)]
    if task == "math500":
        d = list(load_dataset("HuggingFaceH4/MATH-500", split="test")); LEVELS.update({x["problem"]: f"L{x['level']}" for x in d})
        return [(x["problem"], x["answer"]) for x in d]
    if task == "aime25":
        return [(x["problem"], x["answer"]) for x in load_dataset("math-ai/aime25", split="test")]
    if task == "logiqa_en":
        out = []
        for x in load_dataset("hails/agieval-logiqa-en", split="test"):
            q = x["query"].split("Answer Choices:")[0].strip(); q = re.sub(r"^Q:\s*", "", q); q = q.replace(" Q: ", "\n\n").strip()
            opts = [re.sub(r"^\([A-J]\)", "", c).strip() for c in x["choices"]]
            out.append((mc_prompt(q, opts), "ABCDEFGHIJ"[x["gold"][0]]))
        return out
    if task == "mmlu":
        import glob as _g
        d = []
        for c in sorted(os.path.basename(x) for x in _g.glob("/opt/hf_eval/datasets/cais___mmlu/*") if os.path.isdir(x) and os.path.basename(x) not in ("all", "auxiliary_train")):
            d += list(load_dataset("cais/mmlu", c, split="test"))
        d = rnd.sample(d, 1200)
        return [(mc_prompt(x["question"], x["choices"]), "ABCD"[x["answer"]]) for x in d]
    if task == "csqa":
        return [(mc_prompt(x["question"], x["choices"]["text"]), x["answerKey"]) for x in load_dataset("tau/commonsense_qa", split="validation")]
    if task == "humaneval":
        return [("Complete the following Python function.\n\n```python\n" + x["prompt"] + "```", x) for x in load_dataset("openai/openai_humaneval", split="test")]
    if task == "mbpp":
        return [(x["text"] + " Your code should pass these tests:\n\n" + "\n".join(x["test_list"]), x) for x in load_dataset("google-research-datasets/mbpp", "full", split="test")]
    raise KeyError(task)

def answer_key(task, ans):
    """Canonical final answer for majority voting (None when no answer)."""
    if task in ("gsm8k", "gsm_plus"):
        a = re.search(r"answer is \$?(-?[\d,]*\.?\d+)", ans); a = a.group(1) if a else (boxed(ans) or last_num(ans))
        try: return str(float(str(a).replace(",", ""))) if a is not None else None
        except Exception: return a
    if task in ("math500", "aime25"):
        b = boxed(ans); return re.sub(r"\s+", "", b) if b else None
    if task in ("logiqa_en", "mmlu", "csqa"): return mc_letter(ans, "ABCDEFGHIJ")
    return None
def score(task, ans, gold):
    if task in ("gsm8k", "gsm_plus"):
        a = re.search(r"answer is \$?(-?[\d,]*\.?\d+)", ans); a = a.group(1) if a else last_num(ans)
        return num_eq(a, gold) if a is not None else False
    if task in ("math500", "aime25"): return math_ok(ans, gold)
    if task in ("logiqa_en", "mmlu", "csqa"): return mc_letter(ans, "ABCDEFGHIJ") == gold
    if task == "humaneval":
        c = code_of(ans)
        if f"def {gold['entry_point']}" not in c: c = gold["prompt"] + c
        return run_py(c + "\n\n" + gold["test"] + f"\n\ncheck({gold['entry_point']})\n")
    if task == "mbpp":
        return run_py(code_of(ans) + "\n\n" + "\n".join(gold["test_list"]) + "\n")

res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for task in TASKS or ["gsm8k", "math500", "gsm_plus", "aime25", "logiqa_en", "mmlu", "csqa", "humaneval", "mbpp"]:
    t0 = time.time(); its = items(task)
    gens = generate([prompt_ids(u) for u, _ in its])
    if EVK > 1:
        oks, passk = [], []
        for it, gs in zip(its, gens):
            keys = [answer_key(task, answer_part(g[0])) for g in gs]
            cnt = collections.Counter(k for k in keys if k is not None)
            if task in ("humaneval", "mbpp"):
                rs = [score(task, answer_part(g[0]), it[1]) for g in gs]; oks.append(bool(rs[0])); passk.append(any(rs)); continue
            if not cnt: oks.append(False); passk.append(False); continue
            top = cnt.most_common(1)[0][0]; j = keys.index(top)
            oks.append(bool(score(task, answer_part(gs[j][0]), it[1])))
            passk.append(any(score(task, answer_part(g[0]), it[1]) for g in gs if answer_key(task, answer_part(g[0])) is not None))
        gens = [gs[0] for gs in gens]
    elif task in ("math500", "aime25"):          # math_verify's timeouts use signals: main thread
        oks = [score(task, answer_part(g[0]), it[1]) for it, g in zip(its, gens)]
    else:
        with cf.ThreadPoolExecutor(16) as ex:
            oks = list(ex.map(lambda z: score(task, answer_part(z[1][0]), z[0][1]), zip(its, gens)))
    acc = 100.0 * sum(oks) / len(oks); cut = 100.0 * sum(g[1] == "length" for g in gens) / len(gens)
    mt = sum(g[2] for g in gens) / len(gens)
    res[task] = dict(acc=round(acc, 2), n=len(oks), cut_pct=round(cut, 2), mean_tokens=round(mt), seconds=round(time.time() - t0))
    if EVK > 1: res[task].update(metric=f"maj@{EVK}", pass_at_k=round(100.0 * sum(passk) / len(passk), 2))
    if task == "math500":
        lv = collections.defaultdict(list)
        for (u, g), ok in zip(its, oks): lv[LEVELS.get(u, "?")].append(ok)
        res[task]["by_level"] = {k: round(100.0 * sum(v) / len(v), 1) for k, v in sorted(lv.items())}
    print("EVAL", MODE, task, json.dumps(res[task]), flush=True)
    with open(OUT.replace(".json", f"_{task}.jsonl"), "w") as f:
        for (u, g), (t, fr, n), ok in zip(its, gens, oks):
            f.write(json.dumps(dict(q=u[:3000], gold=g if isinstance(g, str) else None, out=t, finish=fr, ok=ok), ensure_ascii=False) + "\n")
    json.dump(res, open(OUT, "w"), indent=1)
