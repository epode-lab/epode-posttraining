#!/usr/bin/env python3
"""InfiniteBench (xinrongzhang2022/InfiniteBench) subset: passkey, number_string, kv_retrieval, longbook_choice_eng,
longbook_qa_chn, code_debug, math_find.

Prompts = the repo's gpt4 (chat) templates (src/prompt.py), generation budgets = eval_utils max_tokens, metrics =
compute_scores.py rules (longx_metrics.ib_score). The whole prompt is middle-truncated to fit L (InfiniteBench's
truncate_input). InfiniteBench is designed for ~100K+ contexts: at L < 128K the retrieval tasks lose their needle to
the truncation for most items, so run it at 128K (the default length list for this bench).
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import RAW, seeded, mean
from longx_longbench import _fit, _subsample
from longx_common import Prompter
from longx_metrics import ib_score

IB = RAW / "xinrongzhang2022__InfiniteBench"
TASKS = ["passkey", "number_string", "kv_retrieval", "longbook_choice_eng", "longbook_qa_chn", "code_debug", "math_find"]
TEMPLATE = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information.\n\n{context}\n\n{input}",
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n\n{input}",
    "kv_retrieval": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",
    "longbook_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\n\nOnly one of the following options is correct, tell me the answer using one single letter (A, B, C, or D). Don't say anything else.\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}",
    "longbook_qa_chn": "请根据以下书籍回答我的问题。\n\n{context}\n\n问题：{question}\n请尽量简短地回答。",
    "code_debug": "There is ONLY ONE function in the large project that is deliberately made to include an obvious error. Please find the function that contains the most obvious errors. I will give you four options to narrow your scope. You can inspect the options and think. Eventually, tell me the answer using one single letter (A, B, C, or D).\n\n{context}\n\nWhich funtion has deliberate error?\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nYou should first find the functions in the options. Repeat their content, inspect through code, and at last give me your answer for the function that has the deliberate and obvious error in A, B, C, or D.",
    "math_find": "{prefix}\n\n{context}\n\n{input}",
}
MAX_NEW = {"passkey": 6, "number_string": 12, "kv_retrieval": 50, "longbook_choice_eng": 40, "longbook_qa_chn": 40,
           "code_debug": 5, "math_find": 3}


def _prompt(task, r):
    ctx = r["context"]
    if task in ("passkey", "number_string", "kv_retrieval"):
        return TEMPLATE[task].format(context=ctx, input=r["input"])
    if task in ("longbook_choice_eng", "code_debug"):
        o = r["options"]
        return TEMPLATE[task].format(context=ctx, question=r["input"], OPTION_A=o[0], OPTION_B=o[1], OPTION_C=o[2], OPTION_D=o[3])
    if task == "longbook_qa_chn":
        return TEMPLATE[task].format(context=ctx, question=r["input"])
    if task == "math_find":
        found = re.findall(r"The .+ of", r["input"])
        target = found[0].lower()[:-3] if found else "the number"
        return TEMPLATE[task].format(prefix=f"What is {target} in the following list?", context=ctx, input=r["input"])
    raise KeyError(task)


def build(tok, L, n=None, seed=0, tasks=None, log=print):
    pr = Prompter(tok, "chat")
    out = []
    for task in tasks or TASKS:
        rows = [json.loads(l) for l in open(IB / f"{task}.jsonl")]
        rows = _subsample(rows, n, f"infinitebench/{task}/{seed}")
        for r in rows:
            t, n0, cut = _fit(tok, pr, _prompt(task, r), L, MAX_NEW[task], False)
            out.append({"id": f"infinitebench/{task}/{L}/{r['id']}", "bench": "infinitebench", "task": task, "length": L,
                        "user": t, "max_new": MAX_NEW[task], "gold": r["answer"], "options": r.get("options") or [],
                        "n_tok_orig": n0, "truncated": bool(cut)})
        log(f"[infinitebench] {task} L={L} n={len(rows)}")
    return out


def score_one(r, pred):
    return ib_score(r["task"], pred, r["gold"], r.get("options"))


def aggregate(reqs, scores):
    by = {}
    for r, s in zip(reqs, scores):
        by.setdefault(r["task"], []).append(s)
    per = {t: round(100 * mean(v), 2) for t, v in by.items()}
    return {"score": round(mean(per.values()), 2), "per_task": per, "n_per_task": {t: len(v) for t, v in by.items()},
            "truncated_frac": round(mean(1.0 if r.get("truncated") else 0.0 for r in reqs), 3)}
