#!/usr/bin/env python3
"""Summary table (markdown, Chinese headers) for one results folder /opt/saga_longctx/results/<name>/.

Rows = lengths, columns = RULER avg, NIAH, NoLiMa, MRCR, LongBench, LongBench v2, InfiniteBench, prefill tok/s,
decode tok/s, KV GiB (theory / vLLM measured). Then a RULER per-task table, the NIAH depth heat map (en / zh) and the
time spent per (bench, length).   usage: python longx_summary.py <name> [<name2> ...]
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import RESULTS, LENGTHS

ORDER = ["2k", "4k", "8k", "16k", "32k", "64k", "128k"]
COLS = [("ruler", "RULER 平均"), ("niah", "NIAH"), ("nolima", "NoLiMa"), ("mrcr", "MRCR"), ("longbench", "LongBench"),
        ("longbench_v2", "LongBench v2"), ("infinitebench", "InfiniteBench")]


def _f(x, nd=1):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def write(name):
    d = RESULTS / name
    res = {}
    for p in d.glob("*_*.json"):
        if p.name == "sysperf.json" or p.name.startswith("summary"):
            continue
        r = json.loads(p.read_text())
        res[(r["bench"], r.get("length_name") or p.stem.rsplit("_", 1)[1])] = r
    sp = json.loads((d / "sysperf.json").read_text()) if (d / "sysperf.json").exists() else {}
    lens = [l for l in ORDER if any(k[1] == l for k in res) or l in sp]
    any_r = next(iter(res.values()), {})
    L = []
    L.append(f"# longx 长上下文评测汇总：{name}\n")
    L.append(f"模型目录 `{any_r.get('model_dir', '?')}`，模式 `{any_r.get('mode', '?')}`，"
             f"global 层 rope_theta 覆盖 `{any_r.get('theta_global')}`（None = 原始 1e5）。数值 ×100（MRCR 为 SequenceMatcher 比例 ×100）。\n")
    hdr = ["长度"] + [c for _, c in COLS] + ["prefill tok/s", "decode tok/s", "KV GiB 理论", "KV GiB vLLM 解码时", "KV GiB vLLM 峰值"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for l in lens:
        row = [l]
        for b, _ in COLS:
            r = res.get((b, l))
            row.append("—" if r is None else f"{_f(r['metrics'].get('score'))} (n={r['n']})")
        s = sp.get(l, {})
        row += [_f(s.get("prefill_tok_s"), 0), _f(s.get("decode_tok_s"), 1),
                _f(s.get("kv_theory", {}).get("total_gib"), 3), _f(s.get("kv_vllm", {}).get("decode_steady_gib"), 3),
                _f(s.get("kv_vllm", {}).get("peak_gib"), 3)]
        L.append("| " + " | ".join(row) + " |")
    # RULER per task
    rl = [l for l in lens if ("ruler", l) in res]
    if rl:
        tasks = list(res[("ruler", rl[0])]["metrics"]["per_task"])
        L.append("\n## RULER 分任务\n")
        L.append("| 任务 | " + " | ".join(rl) + " |")
        L.append("|---|" + "---|" * len(rl))
        for t in tasks:
            L.append(f"| {t} | " + " | ".join(_f(res[("ruler", l)]["metrics"]["per_task"].get(t)) for l in rl) + " |")
    # NIAH heat map
    nl = [l for l in lens if ("niah", l) in res]
    if nl:
        L.append("\n## NIAH 深度热图（每格准确率 %，行 = 长度，列 = needle 深度 %）\n")
        for lang in ("en", "zh"):
            hm = {l: res[("niah", l)]["metrics"].get("heatmap_depth_pct", {}).get(lang) for l in nl}
            depths = next((list(v) for v in hm.values() if v), [])
            if not depths:
                continue
            L.append(f"**{lang}**\n")
            L.append("| 长度 | " + " | ".join(depths) + " |")
            L.append("|---|" + "---|" * len(depths))
            for l in nl:
                L.append(f"| {l} | " + " | ".join(_f((hm[l] or {}).get(dd), 0) for dd in depths) + " |")
            L.append("")
    # other per-task breakdowns
    for b in ("longbench", "longbench_v2", "mrcr", "nolima", "infinitebench"):
        bl = [l for l in lens if (b, l) in res]
        if not bl:
            continue
        L.append(f"\n## {b} 细分\n")
        for l in bl:
            m = res[(b, l)]["metrics"]
            extra = {k: v for k, v in m.items() if k not in ("score", "n_per_task")}
            L.append(f"- {l}: score {_f(m.get('score'))}; " + json.dumps(extra, ensure_ascii=False))
    # timing
    L.append("\n## 用时（生成阶段，秒）\n")
    L.append("| bench | " + " | ".join(lens) + " |")
    L.append("|---|" + "---|" * len(lens))
    for b, _ in COLS:
        if any((b, l) in res for l in lens):
            L.append(f"| {b} | " + " | ".join(_f(res[(b, l)].get("gen_seconds"), 0) if (b, l) in res else "—" for l in lens) + " |")
    out = d / f"summary_{name}.md"
    out.write_text("\n".join(L) + "\n")
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(write(n))
