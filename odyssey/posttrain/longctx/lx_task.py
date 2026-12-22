#!/usr/bin/env python3
"""lx_task.py: long-context evaluation of a model that is already loaded in this process (runner kind "longctx").

    run(model, cfg, out_dir, log) with cfg = {"benches": ["ruler", "niah"], "lengths": "4k,8k,16k,32k", "n": 25, "n_at": {"64k": 10},
                                              "niah_reps": 2, "n_nolima": 64, "n_lbv2": 100, "mode": "chat", "budget": 72000, "seed": 0}
Requests come from the cache made by `longx_run.py --build-only` (built here if missing). Per (bench, length): OUT/<bench>_<len>.json with the
metrics and OUT/preds/<bench>_<len>.jsonl with every answer and score. Returns {"<bench>_<len>": score, ...}; a finished pair is skipped."""
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longx_common as C
import longx_run as R


def run(model, cfg, out_dir, log=print, engine=None):
    out_dir = Path(out_dir); (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    a = SimpleNamespace(n=cfg.get("n", 25), n_at={C.parse_lengths(k)[0][1]: int(v) for k, v in cfg.get("n_at", {}).items()}, niah_reps=cfg.get("niah_reps", 2),
                        n_nolima=cfg.get("n_nolima", 64), n_lbv2=cfg.get("n_lbv2", 100), seed=cfg.get("seed", 0), rebuild=False, ruler_tasks=cfg.get("ruler_tasks"))
    mode = cfg.get("mode", "chat"); tok = C.Tok(); prompter = C.Prompter(tok, mode)
    eng = engine or C.InProcEngine(model, budget=cfg.get("budget", 72000), log=log)
    if engine is None and getattr(model.config, "global_logn_base", 0) and not hasattr(sys.modules[type(model).__module__], "_logn_scale"):
        raise RuntimeError("global_logn_base is set but the loaded model code has no support for it (apply patch_logn.py and restart)")
    summary = {}
    for lname, L in C.parse_lengths(cfg.get("lengths", "4k,8k,16k")):          # length first: a failure loses only the longest lengths
        for bench in cfg.get("benches", ["ruler", "niah"]):
            res_p = out_dir / f"{bench}_{lname}.json"
            if res_p.exists() and not cfg.get("force"):
                summary[f"{bench}_{lname}"] = json.load(open(res_p))["metrics"].get("score"); continue
            reqs, rp = R.build_requests(tok, bench, L, a, log)
            if not reqs:
                json.dump({"bench": bench, "length": L, "n": 0, "metrics": {"score": None}}, open(res_p, "w"), indent=1); continue
            prompts, max_news, cuts = [], [], 0
            for r in reqs:
                ids, mn, cut = C.fit_prompt(tok, prompter, r, L); prompts.append(ids); max_news.append(mn); cuts += cut > 0
            if hasattr(eng, "oracle"): eng.oracle = {r["id"]: R.oracle_text(bench, r) for r in reqs}
            t1 = time.time(); outs = eng.generate(prompts, max_news, rids=[r["id"] for r in reqs]); dt = time.time() - t1
            preds = [tok.decode(g) for g, _ in outs]
            scores = [R.score(bench, r, p) for r, p in zip(reqs, preds)]
            metrics = R.aggregate(bench, reqs, scores, preds); ptoks = [len(p) for p in prompts]
            res = {"bench": bench, "length": L, "length_name": lname, "mode": mode, "n": len(reqs), "seed": a.seed, "metrics": metrics, "gen_seconds": round(dt, 1),
                   "prompt_tokens_total": sum(ptoks), "prompt_tokens_mean": round(sum(ptoks) / len(ptoks)), "prompt_tokens_max": max(ptoks),
                   "gen_tokens_mean": round(sum(len(g) for g, _ in outs) / len(outs), 1),
                   "finish_length_frac": round(sum(1 for _, f in outs if f == "length") / len(outs), 3), "oom_rows": sum(1 for _, f in outs if f == "oom"),
                   "runtime_middle_cuts": cuts, "engine_config": eng.config_seen, "requests_file": str(rp), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with open(out_dir / "preds" / f"{bench}_{lname}.jsonl", "w") as f:
                for r, p, s, (g, fin) in zip(reqs, preds, scores, outs):
                    f.write(json.dumps({"id": r["id"], "task": r.get("task"), "score": s, "finish": fin, "ntok": len(g), "pred": p}, ensure_ascii=False) + "\n")
            tmp = res_p.with_suffix(".partial"); tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False)); os.replace(tmp, res_p)
            summary[f"{bench}_{lname}"] = metrics.get("score")
            log(f"[longctx] {bench} {lname}: n={len(reqs)} score={metrics.get('score')} gen {dt:.0f}s ({sum(ptoks) / max(dt, 1e-6):.0f} prompt tok/s) "
                f"finish_length={res['finish_length_frac']} oom={res['oom_rows']} cuts={cuts}")
    return summary
