#!/usr/bin/env python3
"""judge_think.py EVAL_RESULT_JSON TASK[,TASK] (PRO 6000, 2026-12-18): process check of a thinking model's correct answers.
For every reply that eval_think.py scored correct (evals/<name>_<task>.jsonl), the MoE teacher (vLLM on 127.0.0.1:8400, thinking off,
greedy) reads the problem, the reference answer and the reply and judges whether every step is valid. Reports, per task, the share of
correct answers whose reasoning the judge calls flawed ("right answer, wrong reasoning") and keeps the judge's notes."""
import json, os, re, sys, collections, urllib.request, concurrent.futures as cf
RES, TASKS = sys.argv[1], sys.argv[2].split(",")
PROMPT = """You are checking a student's solution. The final answer is already known to be correct; judge only the reasoning.

Problem:
{q}

Reference answer: {gold}

Student's solution:
{out}

Check every step. Is the reasoning valid from start to end (no wrong calculation, no unjustified jump, no contradiction, no lucky guess)?
Reply on the first line with exactly "VERDICT: VALID" or "VERDICT: FLAWED", then one sentence naming the first wrong step if flawed."""
def ask(r):
    body = dict(model="teacher", messages=[{"role": "user", "content": PROMPT.format(q=r["q"][:3000], gold=r.get("gold") or "(see problem)", out=r["out"][:6000])}],
                max_tokens=200, temperature=0.0, chat_template_kwargs={"enable_thinking": False})
    rq = urllib.request.Request("http://127.0.0.1:8400/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try: t = json.load(urllib.request.urlopen(rq, timeout=600))["choices"][0]["message"]["content"] or ""
    except Exception as e: return None, repr(e)[:100]
    m = re.search(r"VERDICT:\s*(VALID|FLAWED)", t)
    return (m.group(1) if m else None), t.strip()[:400]
R = json.load(open(RES)) if os.path.exists(RES) else {}
for task in TASKS:
    rows = [json.loads(l) for l in open(RES.replace(".json", f"_{task}.jsonl"))]
    ok = [r for r in rows if r["ok"]]
    with cf.ThreadPoolExecutor(64) as ex: verdicts = list(ex.map(ask, ok))
    c = collections.Counter(v for v, _ in verdicts)
    judged = c["VALID"] + c["FLAWED"]
    R.setdefault(task, {})["judge"] = dict(correct=len(ok), judged=judged, flawed=c["FLAWED"], flawed_pct=round(100.0 * c["FLAWED"] / max(1, judged), 1),
                                            valid_acc=round(100.0 * c["VALID"] / max(1, len(rows)), 2))
    with open(RES.replace(".json", f"_{task}_judge.jsonl"), "w") as f:
        for r, (v, t) in zip(ok, verdicts): f.write(json.dumps(dict(q=r["q"][:500], verdict=v, note=t), ensure_ascii=False) + "\n")
    print("JUDGE", task, R[task]["judge"], flush=True)
json.dump(R, open(RES, "w"), indent=1)
