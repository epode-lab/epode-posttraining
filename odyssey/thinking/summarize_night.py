#!/usr/bin/env python3
"""summarize_night.py (PRO 6000, 2026-12-18): one Markdown table of every thinking-model evaluation and the base merges, written to
/opt/think/NIGHT_RESULTS_20261218.md. Reads /opt/think/evals/*.json (eval_think.py / judge_think.py) and the merge summaries."""
import glob, json, os
E = "/opt/think/evals"; OUT = "/opt/think/NIGHT_RESULTS_20261218.md"
TASKS = ["gsm8k", "math500", "gsm_plus", "aime25", "logiqa_en", "mmlu", "csqa", "humaneval", "mbpp"]
rows = []
for name in ["base_nothink", "r1_think", "r1_think_rep105", "r4_think", "r4_think_rep105", "r5_think", "r5_think_maj8", "r6_think", "r6_think_maj8"]:
    f = f"{E}/{name}.json"
    if not os.path.exists(f): continue
    d = json.load(open(f)); rows.append((name, d))
L = ["# 思考版评测汇总（自动生成）", "", "零样本；think = 提示末尾带思考标签；maj8 = 每题采 8 次多数投票（括号内 pass@8）。", "",
     "| 模型 | " + " | ".join(TASKS) + " |", "|---|" + "--:|" * len(TASKS)]
for name, d in rows:
    cells = []
    for t in TASKS:
        v = d.get(t)
        if not v or "acc" not in v: cells.append(""); continue
        c = f"{v['acc']:.1f}"
        if "pass_at_k" in v: c += f" ({v['pass_at_k']:.0f})"
        cells.append(c)
    L.append(f"| {name} | " + " | ".join(cells) + " |")
L += ["", "## 截断率（%）和平均回答 token", "", "| 模型 | " + " | ".join(TASKS) + " |", "|---|" + "--:|" * len(TASKS)]
for name, d in rows:
    L.append(f"| {name} | " + " | ".join(f"{d[t]['cut_pct']:.1f} / {d[t]['mean_tokens']}" if t in d and "cut_pct" in d[t] else "" for t in TASKS) + " |")
L += ["", "## MATH-500 按难度", ""]
for name, d in rows:
    if "math500" in d and "by_level" in d["math500"]: L.append(f"- {name}: " + ", ".join(f"{k} {v}" for k, v in d["math500"]["by_level"].items()))
L += ["", "## 教师评委（答对的题里推理有错的比例）", ""]
for name, d in rows:
    for t in TASKS:
        j = d.get(t, {}).get("judge")
        if j: L.append(f"- {name} {t}: 答对 {j['correct']}，评委判有错 {j['flawed']}（{j['flawed_pct']}%），推理也对的准确率 {j['valid_acc']}")
L += ["", "## 基座合并（核心评测 + BBH + 推理套件，见 /opt/h200_run/evals/SUMMARY.log 和 units/）", ""]
for n in ["ramp_steep_34250", "ramp_steep_34500", "last10_uniform_34500", "last10_linear_34500", "ramp_steep_34750", "cont34500", "cont34750"]:
    r = {}
    for f in glob.glob(f"/opt/h200_run/evals/{n}/units/*.log"):
        for l in open(f, errors="ignore"):
            if l.startswith("FLAGEVAL ") and not l.startswith("FLAGEVAL_DONE"):
                k, v = l[9:].split(" ", 1)
                try: r[k] = json.loads(v)
                except Exception: pass
    if not r: continue
    a8 = ["arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "openbookqa", "sciq", "hellaswag"]
    try: avg8 = round(sum(r[k].get("acc_norm,none", r[k].get("acc,none")) for k in a8) / 8, 2)
    except Exception: avg8 = None
    g = lambda k, m: r.get(k, {}).get(m)
    bbh = g("bbh_cot_fewshot", "exact_match,get-answer") or g("bbh", "exact_match,get-answer")
    L.append(f"- {n}: avg8 {avg8}, MMLU {g('mmlu', 'acc,none')}, MMLU-Pro {g('lmmlu_pro', 'acc,none')}, GSM8K {g('gsm8k_cot', 'exact_match,strict-match')}, "
             f"GSM-Plus {g('gsm_plus', 'exact_match,strict-match')}, MATH {g('minerva_math', 'math_verify,none')}, HE {g('humaneval', 'pass@1,create_test')}, "
             f"MBPP {g('mbpp_lf', 'pass_at_1,none')}, BBH {bbh}, BPB {g('bpb', 'mean_no_fmt')}, reason {r.get('reason')}")
open(OUT, "w").write("\n".join(L) + "\n"); print("written", OUT)
