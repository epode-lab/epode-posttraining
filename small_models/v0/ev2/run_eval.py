#!/usr/bin/env python3
"""Evaluate one model under fixed protocol v2: build/freeze requests -> generate -> score -> score.json."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks as T

ROOT = Path("/opt/epode_ev2")
REQ = ROOT / "requests"
PY = {"epode": "/opt/omni-tide-20261102/.venv/bin/python", "vllm": "/opt/vllm-venv/bin/python"}
RUNTIME = {"note05b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py",
           "verse1b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py",
           "canto3b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py",
           "saga7b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py"}
ALL = ["chat_open", "mtc", "ifeval", "multiif", "gsm8k", "math500", "humanevalplus", "mbppplus"]


def frozen_requests(task):
    """Requests are built once and frozen (sha recorded) so every model sees byte-identical prompts."""
    REQ.mkdir(parents=True, exist_ok=True)
    p = REQ / f"{task}.jsonl"
    if not p.exists():
        rows = T.BUILDERS[task]()
        tmp = p.with_suffix(".partial")
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return p, sha, [json.loads(l) for l in open(p)]


def gen_view(task, rows, dst, min_new=0):
    """What the generator sees: id/messages/user_turns/max_new only (no answers). min_new raises the token budget
    (reasoning protocol: long thinking needs room); prompts stay byte-identical."""
    with open(dst, "w") as f:
        for r in rows:
            g = {k: r[k] for k in ("id", "messages", "user_turns", "system", "max_new") if k in r}
            g["max_new"] = max(g.get("max_new", 1024), min_new)
            f.write(json.dumps(g, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--engine", choices=["epode", "vllm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="note05b")
    ap.add_argument("--chat-kwargs", default="{}")
    ap.add_argument("--tasks", default=",".join(ALL))
    ap.add_argument("--gpu-util", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--min-new", type=int, default=0, help="reasoning protocol: token budget floor per request")
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    out = ROOT / "results" / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "score.json").exists() and not a.build_only:
        print("already scored", out); return
    meta = dict(name=a.name, engine=a.engine, model=a.model, kind=a.kind, chat_kwargs=json.loads(a.chat_kwargs),
                protocol="ev2_chat_greedy_v1" if not a.min_new else f"ev2_reason_greedy_v1_min{a.min_new}", started=time.time(), requests={})
    reqs, gin, gout = {}, [], []
    for t in tasks:
        p, sha, rows = frozen_requests(t)
        meta["requests"][t] = sha
        reqs[t] = rows
        gv = out / f"{t}.gen_in.jsonl"
        gen_view(t, rows, gv, a.min_new)
        gin.append(str(gv)); gout.append(str(out / f"{t}.responses.jsonl"))
    if a.build_only:
        print(json.dumps(meta["requests"], indent=1)); return
    cmd = [PY[a.engine], str(HERE / "gen.py"), "--engine", a.engine, "--model", a.model, "--kind", a.kind,
           "--chat-kwargs", a.chat_kwargs, "--gpu-util", str(a.gpu_util), "--batch", str(a.batch),
           "--requests", *gin, "--outs", *gout]
    if a.engine == "epode":
        cmd += ["--runtime", RUNTIME[a.kind]]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    meta["gen_seconds"] = time.time() - t0
    scores = {}
    for t, go in zip(tasks, gout):
        recs = [json.loads(l) for l in open(go)]
        if a.min_new:  # reasoning models: score only the final answer after the thinking block
            for r in recs:
                r["outputs"] = [o.split("</think>")[-1] if "</think>" in o else o for o in r["outputs"]]
        res, items = T.score(t, reqs[t], recs)
        scores[t] = res
        with open(out / f"{t}.items.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(json.dumps(res, ensure_ascii=False), flush=True)
    meta["finished"] = time.time()
    (out / "score.json").write_text(json.dumps(dict(meta=meta, scores=scores), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
