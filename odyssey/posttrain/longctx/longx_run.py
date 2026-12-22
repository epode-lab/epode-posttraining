#!/usr/bin/env python3
"""longx request builder and scorer self-test for Odyssey: build requests (cached) -> fake engine -> score -> results json.

  python longx_run.py --name build --benches ruler,niah --lengths 4k,8k,16k,32k,64k,128k --n 25 --n-at 64k=15,128k=10 --build-only
  python longx_run.py --name selftest --benches ruler,niah --lengths 4k --engine fake:oracle     (scorers must give ~100)

benches: ruler (13 tasks, n per task), niah (lengths x 10 depths x en/zh, --niah-reps per cell), nolima (--n-nolima items
per length), longbench (21 tasks, n per task), longbench_v2 (--n-lbv2 per length), mrcr (n per needle count per bin),
infinitebench (n per task; meaningful at 128k).
Real model runs go through lx_task.run (the post-training runner's kind "longctx"), which reads the same request cache.
Requests are cached in <LONGX_ROOT>/requests/<bench>/ (mode independent); results go to <LONGX_ROOT>/results/<name>/.
Never prints dataset text (ids, counts and scores only).
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longx_common as C

BENCHES = ["ruler", "niah", "nolima", "longbench", "longbench_v2", "mrcr", "infinitebench"]


# ----------------------------------------------------------------------------- request building (cached)
def build_requests(tok, bench, L, a, log):
    n = a.n_at.get(L, a.n)
    key = {"ruler": f"n{n}", "niah": f"r{a.niah_reps}", "nolima": f"n{a.n_nolima}", "longbench": f"n{n}",
           "longbench_v2": f"n{a.n_lbv2}", "mrcr": f"n{n}", "infinitebench": f"n{n}"}[bench]
    path = C.REQS / bench / f"{L}_{key}_s{a.seed}.jsonl"
    if path.exists() and not a.rebuild:
        return C.read_jsonl(path), path
    t0 = time.time()
    if bench == "ruler":
        import longx_ruler as M
        reqs = M.build(tok, L, n, a.seed, tasks=a.ruler_tasks, log=log)
    elif bench == "niah":
        import longx_niah as M
        reqs = M.build(tok, L, a.niah_reps, a.seed, log=log)
    elif bench == "nolima":
        import longx_nolima as M
        reqs = M.build(tok, L, a.n_nolima, a.seed, log=log)
    elif bench == "longbench":
        import longx_longbench as M
        reqs = M.build(tok, L, n, a.seed, log=log)
    elif bench == "longbench_v2":
        import longx_longbench as M
        reqs = M.build_v2(tok, L, a.n_lbv2, a.seed, log=log)
    elif bench == "mrcr":
        import longx_mrcr as M
        reqs = M.build(tok, L, n, a.seed, all_lengths=tuple(sorted(set(C.LENGTHS.values()) - {1024, 2048})), log=log)
    elif bench == "infinitebench":
        import longx_infinitebench as M
        reqs = M.build(tok, L, n, a.seed, log=log)
    C.write_jsonl(path, reqs)
    log(f"[build] {bench} L={L}: {len(reqs)} requests in {time.time() - t0:.0f}s -> {path}")
    return reqs, path


# ----------------------------------------------------------------------------- scoring dispatch
def score(bench, r, pred):
    if bench == "ruler":
        import longx_ruler as M
        return M.score_one(pred, r["gold"], r["metric"])
    if bench == "niah":
        import longx_niah as M
        return M.score_one(pred, r["gold"])
    if bench == "nolima":
        import longx_nolima as M
        return M.score_one(pred, r["gold"])
    if bench == "longbench":
        import longx_longbench as M
        return M.score_one(r, pred)
    if bench == "longbench_v2":
        import longx_longbench as M
        return M.score_one_v2(r, pred)
    if bench == "mrcr":
        import longx_mrcr as M
        return M.score_one(r, pred)
    if bench == "infinitebench":
        import longx_infinitebench as M
        return M.score_one(r, pred)


def aggregate(bench, reqs, scores, preds):
    if bench == "ruler":
        import longx_ruler as M
    elif bench == "niah":
        import longx_niah as M
    elif bench == "nolima":
        import longx_nolima as M
    elif bench == "longbench":
        import longx_longbench as M
    elif bench == "longbench_v2":
        import longx_longbench as M
        return M.aggregate_v2(reqs, scores, preds)
    elif bench == "mrcr":
        import longx_mrcr as M
    else:
        import longx_infinitebench as M
    return M.aggregate(reqs, scores)


def oracle_text(bench, r):
    """Gold answer as the model would write it (fake:oracle engine, scorer self-test)."""
    g = r["gold"]
    if bench == "ruler":
        return " " + ", ".join(g)
    if bench == "longbench_v2":
        return f"The correct answer is ({g})"
    if bench == "mrcr":
        return g
    if bench == "infinitebench":
        lab = g[0] if isinstance(g, list) else g
        if r["task"] in ("longbook_choice_eng", "code_debug"):
            return "ABCD"[r["options"].index(lab)] if lab in r["options"] else str(lab)
        return str(lab)
    return g[0] if isinstance(g, list) else str(g)


# ----------------------------------------------------------------------------- main
def parse_n_at(s):
    out = {}
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("=")
        out[C.parse_lengths(k)[0][1]] = int(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--name", required=True, help="results folder name, e.g. mix07_chat")
    ap.add_argument("--mode", choices=["chat", "base"], default="chat")
    ap.add_argument("--benches", default="ruler,niah")
    ap.add_argument("--lengths", default="4k,8k,16k,32k")
    ap.add_argument("--n", type=int, default=25, help="per task (ruler/longbench/infinitebench), per needle count (mrcr)")
    ap.add_argument("--n-at", type=parse_n_at, default={}, help="per-length override of --n, e.g. 32k=10,64k=5")
    ap.add_argument("--niah-reps", type=int, default=2)
    ap.add_argument("--n-nolima", type=int, default=64)
    ap.add_argument("--n-lbv2", type=int, default=100)
    ap.add_argument("--ruler-tasks", default=None, type=lambda s: s.split(","))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--theta-global", type=float, default=None)
    ap.add_argument("--engine", default="fake:oracle")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for the engine")
    ap.add_argument("--kv-gb", type=float, default=10.0)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=None, help="engine max_model_len (default: largest length)")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    lengths = C.parse_lengths(a.lengths)
    benches = a.benches.split(",")
    assert all(b in BENCHES for b in benches), benches
    out_dir = C.RESULTS / a.name
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    (C.ROOT / "logs").mkdir(parents=True, exist_ok=True)
    logf = open(C.ROOT / "logs" / f"longx_run_{a.name}.log", "a")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"[longx] start name={a.name} model={a.model} mode={a.mode} benches={benches} lengths={[x for x, _ in lengths]} "
        f"theta_global={a.theta_global} engine={a.engine} gpu={a.gpu}")
    tok = C.Tok()
    todo = []
    for lname, L in lengths:            # length-first: a timeout loses only the longest lengths
        for bench in benches:
            res_p = out_dir / f"{bench}_{lname}.json"
            if res_p.exists() and not a.force and not a.build_only:
                log(f"[skip] {bench} {lname}: {res_p} exists"); continue
            reqs, rp = build_requests(tok, bench, L, a, log)
            todo.append((bench, lname, L, reqs, rp, res_p))
    if a.build_only or not todo:
        log("[longx] build-only / nothing to run"); return

    prompter = C.Prompter(tok, a.mode)
    max_len = a.max_len or max(L for _, _, L, _, _, _ in todo)
    t0 = time.time()
    assert a.engine.startswith("fake:"), "real runs go through lx_task.run (runner kind longctx); this script builds requests and self-tests"
    eng = C.FakeEngine(tok, a.engine.split(":")[1])
    log(f"[engine] {a.engine} max_len={max_len} load {time.time() - t0:.0f}s config={json.dumps(eng.config_seen)}")

    for bench, lname, L, reqs, rp, res_p in todo:
        if not reqs:
            log(f"[run] {bench} {lname}: no requests (empty bin)")
            json.dump({"model": a.name, "bench": bench, "length": L, "n": 0, "metrics": {"score": None}},
                      open(res_p, "w"), indent=1)
            continue
        prompts, max_news, cuts = [], [], 0
        for r in reqs:
            ids, mn, cut = C.fit_prompt(tok, prompter, r, L)
            prompts.append(ids); max_news.append(mn); cuts += cut > 0
        if a.engine.startswith("fake"):
            eng.oracle = {r["id"]: oracle_text(bench, r) for r in reqs}
        t1 = time.time()
        outs = eng.generate(prompts, max_news, rids=[r["id"] for r in reqs])
        dt = time.time() - t1
        preds = [tok.decode(g) for g, _ in outs]
        scores = [score(bench, r, p) for r, p in zip(reqs, preds)]
        metrics = aggregate(bench, reqs, scores, preds)
        ptoks = [len(p) for p in prompts]
        res = {"model": a.name, "model_dir": a.model, "mode": a.mode, "theta_global": a.theta_global, "bench": bench,
               "length": L, "length_name": lname, "n": len(reqs), "seed": a.seed, "metrics": metrics,
               "gen_seconds": round(dt, 1), "prompt_tokens_total": sum(ptoks),
               "prompt_tokens_mean": round(sum(ptoks) / len(ptoks)), "prompt_tokens_max": max(ptoks),
               "gen_tokens_mean": round(sum(len(g) for g, _ in outs) / len(outs), 1),
               "finish_length_frac": round(sum(1 for _, f in outs if f == "length") / len(outs), 3),
               "runtime_middle_cuts": cuts, "engine": a.engine, "engine_config": eng.config_seen,
               "engine_max_len": max_len, "requests_file": str(rp),
               "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(out_dir / "preds" / f"{bench}_{lname}.jsonl", "w") as f:
            for r, p, s, (g, fin) in zip(reqs, preds, scores, outs):
                f.write(json.dumps({"id": r["id"], "task": r.get("task"), "score": s, "finish": fin, "ntok": len(g),
                                    "pred": p}, ensure_ascii=False) + "\n")
        tmp = res_p.with_suffix(".partial")
        tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        os.replace(tmp, res_p)
        log(f"[run] {bench} {lname}: n={len(reqs)} score={metrics.get('score')} gen {dt:.0f}s "
            f"({sum(ptoks) / max(dt, 1e-6):.0f} prompt tok/s) finish_length={res['finish_length_frac']} cuts={cuts}")
    import longx_summary
    p = longx_summary.write(a.name)
    log(f"[longx] done in {time.time() - t0:.0f}s; summary {p}")


if __name__ == "__main__":
    main()
