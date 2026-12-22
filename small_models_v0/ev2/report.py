#!/usr/bin/env python3
"""Collect ev2 results into a Chinese markdown table. usage: report.py [name ...]  (default: all results)"""
import json, sys
from pathlib import Path

R = Path("/opt/epode_ev2/results")
COLS = [("自然结束率", "chat_open", "natural_stop"), ("异常复读率", "chat_open", "repetition"), ("多轮约束", "mtc", "pass_rate"),
        ("IFEval", "ifeval", "prompt_level_strict_acc"), ("Multi-IF", "multiif", "all_avg"), ("GSM8K", "gsm8k", "acc"),
        ("MATH500", "math500", "acc"), ("HumanEval+", "humanevalplus", "pass@1_plus"), ("MBPP+", "mbppplus", "pass@1_plus")]
LL = [("MMLU", "mmlu_5shot"), ("常识8项", "avg8")]


def row(name):
    s = json.loads((R / name / "score.json").read_text())["scores"] if (R / name / "score.json").exists() else {}
    l = json.loads((R / name / "loglik.json").read_text())["scores"] if (R / name / "loglik.json").exists() else {}
    cells = []
    for _, t, k in COLS:
        v = s.get(t, {}).get(k)
        cells.append("—" if v is None else f"{100 * v:.1f}")
    for _, k in LL:
        v = l.get(k)
        cells.append("—" if v is None else f"{100 * v:.1f}")
    return cells


def main():
    names = sys.argv[1:] or sorted(p.name for p in R.iterdir() if (p / "score.json").exists() or (p / "loglik.json").exists())
    head = ["模型"] + [c[0] for c in COLS] + [c[0] for c in LL]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for n in names:
        print("| " + " | ".join([n] + row(n)) + " |")


if __name__ == "__main__":
    main()
