#!/usr/bin/env python3
"""rl_sample4.py CKPT CFG TOKENIZER OUT_DIR (RTX PRO 6000, 2026-12-17): rl_sample3.py with generation moved to a vLLM server running the
Odyssey port (/opt/epode_vllm, started by factory.sh; RL_VLLM_URL, RL_CONC concurrent requests). Prompts, verifiers and output are
unchanged; each task now stops at the marker its parser cuts at (next "Q:", next "Problem:", "[DONE]", the function STOPS), so no
tokens are generated past the answer. CKPT is only recorded. --- rl_sample3.py (H200 / RTX PRO 6000, 2026-12-16; rl_sample.py of 2026-12-15 plus three tasks, a metamath offset
and an optional settings file /opt/h200_run/rl/SAMPLER_ENV with KEY=VALUE lines that override the environment): on-policy samples with verified rewards, the raw material for the
reinforcement-learning stage of Odyssey (expert iteration / reward-weighted fine-tuning on the H200). Only TRAIN splits are used, never a
test split of any benchmark we report. For each problem K samples (temperature RL_T, nucleus RL_P) from the ramp-merged model, each
checked by a verifier; everything is written incrementally as JSON lines (one problem per line: prompt-free question, gold, every sample
with its reward), so a partial run is usable.
  gsm8k_train : GSM8K train (7,473), lm-eval gsm8k_cot 8-shot prompt (fixed exemplars), reward = final number equals gold
  mbpp_train  : MBPP train+validation (464), lm-eval mbpp 3-shot prompt, reward = program passes its 3 asserts (subprocess, 10 s)
  metamath    : MetaMathQA GSM_Rephrased / GSM_SV / GSM_FOBAR (rewrites of GSM8K TRAIN questions), numeric gold, same prompt as gsm8k
  math_train  : MATH (Hendrycks) TRAIN split, all seven subjects, own fixed 4-shot prompt built from four short train problems (these four
                are not sampled), reward = normalised final answer equals the normalised last \\boxed{} of the reference solution
  synth_fn    : function-writing tasks of fn_tasks.py (written for this stage, hidden tests from a reference implementation),
                prompt = signature + docstring with two examples, reward = all hidden tests and both examples pass (subprocess, 10 s)
  metamath_math: MetaMathQA rewrites of MATH TRAIN problems (types MATH_*), gold = the response's final 'The answer is: X', same
                prompt and answer check as math_train
RL_SKIP_METAMATH skips that many metamath problems of the fixed shuffle (the first 9,264 were sampled on 2026-12-15).
RL_TASKS picks the tasks in order; RL_K_<TASK>, RL_N_<TASK> (0 = all), RL_ROWS (rows per generation batch), RL_STOP_AT (UTC epoch)."""
import json, os, random, re, subprocess, sys, tempfile, time
_SE = os.environ.get("SAMPLER_ENV_FILE", "/opt/h200_run/rl/SAMPLER_ENV")
if os.path.exists(_SE):
    for _l in open(_SE):
        if "=" in _l and not _l.startswith("#"): os.environ[_l.split("=", 1)[0].strip()] = _l.split("=", 1)[1].strip()
from concurrent.futures import ThreadPoolExecutor
CK, CFG, TOKJ, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
T = float(os.environ.get("RL_T", "0.8")); P = float(os.environ.get("RL_P", "0.95")); ROWS = int(os.environ.get("RL_ROWS", "512"))
STOP_AT = float(os.environ.get("RL_STOP_AT", "0")); WHAT = os.environ.get("RL_TASKS", "gsm8k_train,mbpp_train,metamath").split(",")
sys.path.insert(0, "/opt/flag_eval")
from tokenizers import Tokenizer
from lm_eval.tasks import TaskManager, get_task_dict
tok = Tokenizer.from_file(TOKJ); enc = lambda s: tok.encode(s, add_special_tokens=False).ids
T0 = time.time(); import urllib.request
URL = os.environ.get("RL_VLLM_URL", "http://127.0.0.1:8399/v1/completions"); MODEL = os.environ.get("RL_VLLM_MODEL", "odyssey"); CONC = int(os.environ.get("RL_CONC", "256"))
def env(name, task, default): return int(os.environ.get(f"RL_{name}_{task.upper()}", str(default)))
def late(): return STOP_AT and time.time() >= STOP_AT


def _gen(ids, max_new, k, stop):
    body = {"model": MODEL, "prompt": ids, "n": k, "temperature": T, "top_p": P, "max_tokens": max_new, "stop": (stop or [])[:4], "stop_token_ids": [0]}   # the server takes at most 4 stop strings; the parsers still cut at every marker
    err = None
    for attempt in range(6):
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=7200)
            return [c["text"] for c in sorted(json.load(r)["choices"], key=lambda c: c["index"])]
        except Exception as e:
            err = e; body_err = getattr(e, 'read', lambda: b'')()[:300]
            if body_err: print('VLLM_HTTP_ERROR', body_err, flush=True)
            time.sleep(10 * (attempt + 1))
    raise err


def sample(prompts, max_new, k, stop=None):
    """yields (problem index, k strings) in prompt order; up to CONC requests (each with n=k) in flight on the vLLM server"""
    W = 2048
    with ThreadPoolExecutor(CONC) as ex:
        for b in range(0, len(prompts), W):
            if late(): return
            fs = [(i, ex.submit(_gen, prompts[i], max_new, k, stop)) for i in range(b, min(b + W, len(prompts)))]
            for i, f in fs:
                yield i, f.result()


def num(text):
    seg = re.split(r"\n\s*Q:|\nQuestion:", text)[0]
    a = re.findall(r"The answer is \$?(-?[0-9][0-9,\.]*)", seg); mm = a or re.findall(r"-?\$?[0-9][0-9,\.]*", seg)
    if not mm: return None, seg
    s = (a[0] if a else mm[-1]).replace(",", "").replace("$", "").rstrip(".")
    try: return float(s), seg
    except ValueError: return None, seg


def run_numeric(name, questions, gold, k, prompts):
    out = open(f"{OUT}/{name}.jsonl", "a"); done = 0; hit = 0; tot = 0; t1 = time.time()
    for i, res in sample(prompts, 192, k, ["\nQ:", "\n\nQ:", "\nQuestion:"]):
        ss = []
        for x in res:
            a, seg = num(x); ok = a is not None and abs(a - gold[i]) < 1e-4; ss.append({"text": seg, "ans": a, "ok": ok, "has_marker": "The answer is" in seg})
        out.write(json.dumps({"task": name, "i": i, "question": questions[i], "gold": gold[i], "samples": ss}, ensure_ascii=False) + "\n"); out.flush()
        done += 1; hit += any(s["ok"] for s in ss); tot += sum(s["ok"] for s in ss)
        if done % 64 == 0: print(f"  {name} {done}/{len(prompts)} problems, sample acc {tot / (done * k):.3f}, solved>=1 {hit / done:.3f}, {time.time() - t1:.0f} s", flush=True)
    print("RLSAMPLE", name, json.dumps({"problems": done, "of": len(prompts), "k": k, "sample_acc": tot / max(1, done * k), "solved_at_least_once": hit / max(1, done), "seconds": time.time() - t1}), flush=True)


def gsm_prompts(t, qs):
    return [[0] + enc(t.fewshot_context({"question": q, "answer": "#### 0"}, 8)) for q in qs]


for name in WHAT:
    if late(): break
    try:
        if name == "gsm8k_train":
            t = get_task_dict(["gsm8k_cot"], TaskManager())["gsm8k_cot"]; docs = list(t.dataset["train"]); n = env("N", name, 0)
            if n: docs = docs[:n]
            qs = [d["question"] for d in docs]; gold = [float(d["answer"].split("####")[-1].strip().replace(",", "")) for d in docs]
            run_numeric(name, qs, gold, env("K", name, 16), gsm_prompts(t, qs))
        elif name == "metamath":
            os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["HF_DATASETS_OFFLINE"] = "0"
            import datasets
            ds = datasets.load_dataset("meta-math/MetaMathQA", split="train"); rows = []
            for d in ds:
                if d["type"] not in ("GSM_Rephrased", "GSM_SV", "GSM_FOBAR"): continue
                mm = re.findall(r"The answer is:? \$?(-?[0-9][0-9,\.]*)", d["response"])
                if not mm: continue
                try: g = float(mm[-1].replace(",", "").rstrip("."))
                except ValueError: continue
                rows.append((d["type"], d["query"], g))
            random.Random(20261215).shuffle(rows); n = env("N", name, 6000); sk = int(os.environ.get("RL_SKIP_METAMATH", "0")); rows = rows[sk:sk + n] if n else rows[sk:]
            t = get_task_dict(["gsm8k_cot"], TaskManager())["gsm8k_cot"]; qs = [r[1] for r in rows]
            json.dump([r[0] for r in rows], open(f"{OUT}/metamath_types.json", "w"))
            run_numeric(name, qs, [r[2] for r in rows], env("K", name, 8), gsm_prompts(t, qs))
        elif name == "mbpp_train":
            t = get_task_dict(["mbpp"], TaskManager())["mbpp"]; docs = [d for sp in ("train", "validation") if sp in t.dataset for d in t.dataset[sp]]
            n = env("N", name, 0); k = env("K", name, 32)
            if n: docs = docs[:n]
            prompts = [[0] + enc(t.fewshot_context(d, 3)) for d in docs]; out = open(f"{OUT}/{name}.jsonl", "a"); done = 0; hit = 0; tot = 0; t1 = time.time()
            def run(args):
                d, comp = args; prog = (d.get("test_setup_code") or "") + "\n" + comp + "\n\n" + "\n".join(d["test_list"]) + "\n"
                with tempfile.TemporaryDirectory() as td:
                    f = os.path.join(td, "p.py"); open(f, "w").write(prog)
                    try: return subprocess.run([sys.executable, f], capture_output=True, timeout=10, cwd=td).returncode == 0
                    except Exception: return False
            for i, res in sample(prompts, 320, k, ["[DONE]"]):
                comps = [x.split("[DONE]")[0].rstrip() for x in res]
                with ThreadPoolExecutor(32) as ex: oks = list(ex.map(run, [(docs[i], c) for c in comps]))
                out.write(json.dumps({"task": name, "i": i, "task_id": docs[i].get("task_id"), "text": docs[i]["text"], "test_list": docs[i]["test_list"],
                                      "samples": [{"text": c, "ok": o} for c, o in zip(comps, oks)]}, ensure_ascii=False) + "\n"); out.flush()
                done += 1; hit += any(oks); tot += sum(oks)
                if done % 32 == 0: print(f"  {name} {done}/{len(prompts)} problems, sample acc {tot / (done * k):.3f}, solved>=1 {hit / done:.3f}, {time.time() - t1:.0f} s", flush=True)
            print("RLSAMPLE", name, json.dumps({"problems": done, "of": len(prompts), "k": k, "sample_acc": tot / max(1, done * k), "solved_at_least_once": hit / max(1, done), "seconds": time.time() - t1}), flush=True)
        elif name in ("math_train", "metamath_math"):
            os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["HF_DATASETS_OFFLINE"] = "0"
            import datasets
            def boxed(sol):
                i = sol.rfind("\\boxed{")
                if i < 0: return None
                j = i + 7; depth = 1
                while j < len(sol) and depth:
                    depth += (sol[j] == "{") - (sol[j] == "}"); j += 1
                return sol[i + 7:j - 1] if depth == 0 else None
            def norm(a):
                a = re.sub(r"\\text\{([^{}]*)\}", r"\1", a or ""); a = re.sub(r"\\(left|right|!|,|;| )", "", a).replace("dfrac", "frac").replace("tfrac", "frac").replace("$", "").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "")
                return re.sub(r"\s+", "", a).rstrip(".")
            base = []
            for cfg in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
                for d in datasets.load_dataset("EleutherAI/hendrycks_math", cfg, split="train"):
                    g = boxed(d["solution"])
                    if g and len(d["problem"]) < 700 and "[asy]" not in d["problem"]: base.append((d["type"], d["level"], d["problem"].strip(), g, d["solution"].strip()))
            random.Random(20261216).shuffle(base); shots = [r for r in base if len(r[4]) < 420 and "[asy]" not in r[4]][:4]
            if name == "math_train": rows = [r for r in base if r not in shots]
            else:
                rows = []
                for d in datasets.load_dataset("meta-math/MetaMathQA", split="train"):
                    if not d["type"].startswith("MATH"): continue
                    mm = re.search(r"The answer is:\s*(.+?)\s*$", d["response"].strip())
                    if mm and len(d["query"]) < 700 and "[asy]" not in d["query"] and len(mm.group(1)) < 60: rows.append((d["type"], "", d["query"].strip(), mm.group(1), ""))
                random.Random(20261217).shuffle(rows)
            n = env("N", name, 3000); sk = int(os.environ.get("RL_SKIP_" + name.upper(), "0")); rows = rows[sk:sk + n] if n else rows[sk:]; k = env("K", name, 6)      # RL_SKIP_<TASK>: problems of the fixed shuffle already sampled
            head = "".join(f"Problem:\n{p}\n\nSolution:\n{s} Final Answer: The final answer is ${g}$.\n\n" for _, _, p, g, s in shots)
            prompts = [[0] + enc(head + f"Problem:\n{r[2]}\n\nSolution:\n") for r in rows]; out = open(f"{OUT}/{name}.jsonl", "a"); done = 0; hit = 0; tot = 0; t1 = time.time()
            json.dump(dict(shots=[r[2] for r in shots], head=head), open(f"{OUT}/math_train_prompt.json", "w"))
            for i, res in sample(prompts, 384, k, ["\nProblem:", "\n\nProblem:"]):
                ss = []
                for x in res:
                    seg = re.split(r"\n\s*Problem:", x)[0]; mm = re.search(r"Final Answer: The final answer is \$?(.+?)\$?\.?\s*(?:I hope|\n|$)", seg); a = mm.group(1) if mm else boxed(seg)
                    ok = a is not None and norm(a) == norm(rows[i][3]) and norm(a) != ""; ss.append({"text": seg[:mm.end()].strip() if mm else seg.strip(), "ans": a, "ok": ok, "has_marker": bool(mm)})
                out.write(json.dumps({"task": name, "i": i, "question": rows[i][2], "gold": rows[i][3], "type": rows[i][0], "level": rows[i][1], "samples": ss}, ensure_ascii=False) + "\n"); out.flush()
                done += 1; hit += any(s["ok"] for s in ss); tot += sum(s["ok"] for s in ss)
                if done % 64 == 0: print(f"  {name} {done}/{len(prompts)} problems, sample acc {tot / (done * k):.3f}, solved>=1 {hit / done:.3f}, {time.time() - t1:.0f} s", flush=True)
            print("RLSAMPLE", name, json.dumps({"problems": done, "of": len(prompts), "k": k, "sample_acc": tot / max(1, done * k), "solved_at_least_once": hit / max(1, done), "seconds": time.time() - t1}), flush=True)
        elif name == "synth_fn":
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from fn_tasks2 import make_tasks                      # fn_tasks.py + the harder second batch (55 families)
            tasks = make_tasks(env("N", name, 2000), int(os.environ.get("RL_FN_SEED", "20261216"))); k = env("K", name, 8); STOPS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\n```", "\nassert", "\n>>>"]
            prompts = [[0] + enc(t["prompt"]) for t in tasks]; out = open(f"{OUT}/{name}.jsonl", "a"); done = 0; hit = 0; tot = 0; t1 = time.time()
            def cut(x):
                e = min([x.find(s) for s in STOPS if s in x] or [len(x)]); return x[:e].rstrip()
            def run(args):
                t, comp = args; prog = t["prompt"] + comp + "\n\n" + "\n".join(f"assert {t['name']}(*{a!r}) == {v!r}" for a, v in t["examples"] + t["tests"]) + "\n"
                with tempfile.TemporaryDirectory() as td:
                    f = os.path.join(td, "p.py"); open(f, "w").write(prog)
                    try: return subprocess.run([sys.executable, "-I", f], capture_output=True, timeout=10, cwd=td).returncode == 0
                    except Exception: return False
            for i, res in sample(prompts, 256, k, ["\ndef ", "\n#", "\nassert", "\nprint("]):
                comps = [cut(x) for x in res]
                with ThreadPoolExecutor(16) as ex: oks = list(ex.map(run, [(tasks[i], c) for c in comps]))
                out.write(json.dumps({"task": name, "i": i, "name": tasks[i]["name"], "family": tasks[i]["family"], "prompt": tasks[i]["prompt"], "samples": [{"text": c, "ok": o} for c, o in zip(comps, oks)]}, ensure_ascii=False) + "\n"); out.flush()
                done += 1; hit += any(oks); tot += sum(oks)
                if done % 32 == 0: print(f"  {name} {done}/{len(prompts)} problems, sample acc {tot / (done * k):.3f}, solved>=1 {hit / done:.3f}, {time.time() - t1:.0f} s", flush=True)
            print("RLSAMPLE", name, json.dumps({"problems": done, "of": len(prompts), "k": k, "sample_acc": tot / max(1, done * k), "solved_at_least_once": hit / max(1, done), "seconds": time.time() - t1}), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print("RLSAMPLE_FAILED", name, repr(e)[:300], flush=True)
print("RLSAMPLE_DONE", f"{time.time() - T0:.0f} s", flush=True)
