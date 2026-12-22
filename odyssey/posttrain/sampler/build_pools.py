#!/usr/bin/env python3
"""build_pools.py OUT_DIR: problem pools with verifiable answers for sampling (pt_sample.py), reward-filtered training and RL.
  math.jsonl  OpenMathInstruct-2 rows and GSM8K train rows of /opt/posttrain_v1/data/raw (gold = expected answer) + MATH train (gold = last boxed
              value of the reference solution). Benchmark test sets are not used; every prompt is also checked against the decontamination index.
  code.jsonl  function-writing tasks written for this project (/opt/h200_run/rl/fn_tasks.py, fn_tasks2.py: hidden tests from a reference
              implementation, none from HumanEval / MBPP) + MBPP train and validation (never the MBPP test split).
  if.jsonl    the project's constraint prompts (ifb_prompts.jsonl: a base request + 1-2 constraints from the IFEval registry; not the 541 IFEval prompts).
Rows: {"id", "kind", "prompt", ...} as pt_sample.py expects. Deterministic order (seeded shuffle)."""
import json, os, random, re, sys
sys.path[:0] = ["/opt/posttrain_v1/code", "/data/posttrain_b300_backup/code", "/opt/posttrain_v1/pylib", "/opt/h200_run/rl"]
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); rnd = random.Random(20261222)
from decontam import Index
idx = Index.load("/data/posttrain_b300_backup/data/decontam/index_v1d.pkl" if os.path.exists("/data/posttrain_b300_backup/data/decontam/index_v1d.pkl") else "/opt/posttrain_v1/data/decontam/index_v1c.pkl")
st = {}


def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j = i + 7; d = 1
    while j < len(s) and d:
        d += s[j] == "{"; d -= s[j] == "}"; j += 1
    return s[i + 7:j - 1] if d == 0 else None


math = []; cont = 0
for src in ("omi2", "gsm8k_train"):
    for l in open(f"/opt/posttrain_v1/data/raw/{src}.jsonl"):
        r = json.loads(l); us = [m["content"] for m in r["messages"] if m["role"] == "user"]
        if r.get("answer") in (None, "", "None") or len(us) != 1 or not (20 <= len(us[0]) <= 1500): continue
        if idx.hits(us[0]): cont += 1; continue
        math.append(dict(id=r["id"], kind="math", prompt=us[0].strip(), gold=str(r["answer"]).replace(",", "") if src == "gsm8k_train" else str(r["answer"]), src=src))
try:
    from datasets import load_dataset
    for c in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for k, x in enumerate(load_dataset("EleutherAI/hendrycks_math", c, split="train")):
            g = last_boxed(x["solution"])
            if g is None or idx.hits(x["problem"]): cont += g is not None; continue
            math.append(dict(id=f"mathtrain_{c}_{k:05d}", kind="math", prompt=x["problem"].strip(), gold=g, src="math_train", level=x.get("level")))
except Exception as e: print("MATH train not loaded:", repr(e)[:200])
rnd.shuffle(math)
with open(f"{OUT}/math.jsonl", "w") as f:
    for r in math: f.write(json.dumps(r, ensure_ascii=False) + "\n")
st["math"] = {s: sum(1 for r in math if r["src"] == s) for s in ("omi2", "gsm8k_train", "math_train")}; st["math_dropped_by_decontamination"] = cont

code = []
ASK = "Complete the following Python function. Reply with the full function in one Python code block.\n\n```python\n{}\n```"
for mod, n in (("fn_tasks", 5000), ("fn_tasks2", 5000)):
    try:
        M = __import__(mod)
        for k, t in enumerate(M.make_tasks(n, 20261222)):
            tests = "\n".join(f"assert {t['name']}(*{a!r}) == {v!r}" for a, v in list(t["examples"]) + list(t["tests"]))
            code.append(dict(id=f"{mod}_{k:05d}", kind="code", prompt=ASK.format(t["prompt"].rstrip()), tests=tests, src=mod, family=t.get("family")))
    except Exception as e: print(mod, "not loaded:", repr(e)[:200])
try:
    for sp in ("train", "validation"):
        for x in load_dataset("google-research-datasets/mbpp", "full", split=sp):
            tests = (x.get("test_setup_code") or "") + "\n" + "\n".join(x["test_list"])
            code.append(dict(id=f"mbpp_{sp}_{x['task_id']}", kind="code", prompt=x["text"] + " Your code should pass these tests:\n\n" + "\n".join(x["test_list"]), tests=tests, src="mbpp_train"))
except Exception as e: print("mbpp train not loaded:", repr(e)[:200])
rnd.shuffle(code)
with open(f"{OUT}/code.jsonl", "w") as f:
    for r in code: f.write(json.dumps(r, ensure_ascii=False) + "\n")
st["code"] = {s: sum(1 for r in code if r["src"] == s) for s in ("fn_tasks", "fn_tasks2", "mbpp_train")}

n = 0
with open(f"{OUT}/if.jsonl", "w") as f:
    for l in open("/data/posttrain_b300_backup/data/ifb_prompts.jsonl"):
        r = json.loads(l); f.write(json.dumps(dict(id=r["id"], kind="if", prompt=r["prompt"], instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]), ensure_ascii=False) + "\n"); n += 1
st["if"] = n
json.dump(st, open(f"{OUT}/MANIFEST.json", "w"), indent=1); print(json.dumps(st))
