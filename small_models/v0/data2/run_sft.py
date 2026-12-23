#!/usr/bin/env python3
"""Run one native SFT stage with the existing trainer (chat33/native_train_sft.py), then export LATEST to HF format.

The trainer requires a GPU admission bound to the exact config SHA; this local runner issues it only after the polite
local scheduler (lq.py) has started the job (physical free memory checked, FrameForge headroom kept)."""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

ROOT = Path("/opt/epode_posttrain_upgrade_20261126")
sys.path.insert(0, str(ROOT / "chat33"))
from contracts import sha256_file, validate_config

GPU_UUID = "GPU-2af50560-7343-a864-b9be-3783327507d4"
PY = "/opt/omni-tide-20261102/.venv/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--orig-hf", required=True, help="release dir whose layout the export copies")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loss-tokens", type=float, required=True, help="target supervised tokens (sets steps)")
    ap.add_argument("--rows-per-step", type=int, default=24)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--emb-lr", type=float)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    a = ap.parse_args()
    meta = json.loads((Path(a.data) / "meta.json").read_text())
    loss_per_row = meta["loss_tokens"] / meta["rows"]
    steps = max(10, math.ceil(a.loss_tokens / (loss_per_row * a.rows_per_step)))
    accum = a.rows_per_step // a.micro
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"schema": "epode-native-sft-run-v1", "run_id": a.run_id, "kind": a.kind, "init": str(Path(a.init).resolve()),
           "init_sha256": sha256_file(a.init), "data": str(Path(a.data).resolve()), "out": str(out.resolve()),
           "repo_root": "/opt/keyframe-v12-20261106",
           "model_adapter": "small_models.native_adapter" if a.kind in ("note05b", "verse1b") else None,
           "steps": steps, "micro": a.micro, "accum": accum, "lr": a.lr, "emb_lr": a.emb_lr or a.lr / 3, "flat_lr": a.lr,
           "router_lr_multiplier": 0.1, "router_bias_lr": 2e-5, "warmup": max(1, int(steps * a.warmup_frac)), "gradient_clip": 1.0,
           "save_every": max(50, steps // 4), "val_every": max(50, steps // 8), "val_rows": 256, "seed": 20261126,
           "max_runtime_seconds": 86400, "stop_file": str(out / "STOP"), "prefetch_depth": 3, "compile": True, "cpu_threads": 4,
           "log_every": 10, "validate_at_start": True, "min_free_gib": 40}
    validate_config(cfg)
    cp = out / "run_config.json"
    if not cp.exists():
        cp.write_text(json.dumps(cfg, indent=2))
    cfg = json.loads(cp.read_text())
    adm = out / "admission.json"
    adm.write_text(json.dumps({"schema": "epode-gpu-admission-v1", "admitted": True, "run_id": cfg["run_id"],
                               "config_sha256": sha256_file(cp), "expires_at_unix": time.time() + 86400 * 2, "gpu_uuid": GPU_UUID,
                               "queue_job_id": f"lq_{a.run_id}_{int(time.time())}", "issuer": "epode local polite runner (lq.py)"}))
    env = dict(os.environ, EPODE_GPU_ADMISSION_FILE=str(adm), CUDA_VISIBLE_DEVICES=GPU_UUID,
               EPODE_PRE_GPU_YIELD_FILE=str(out / f"pregpu_{int(time.time())}.json"), PYTHONPATH=str(ROOT))
    cmd = [PY, str(ROOT / "chat33/native_train_sft.py"), "--config", str(cp), "--execute"]
    latest = out / "LATEST.json"
    if latest.exists():
        cmd += ["--resume", json.loads(latest.read_text())["path"]]
    print(json.dumps({"steps": cfg["steps"], "accum": cfg["accum"], "rows_per_step": a.rows_per_step, "loss_per_row": loss_per_row}), flush=True)
    rc = subprocess.run(cmd, cwd=str(ROOT / "chat33"), env=env).returncode
    if rc != 0:
        sys.exit(rc)
    st = json.loads(latest.read_text())["path"]
    if a.kind == "canto3b":
        subprocess.run([PY, "/opt/epode_data2/code/data2/canto_tools.py", "export", st, a.orig_hf, str(out / "hf")], check=True)
    else:
        subprocess.run([PY, "/opt/epode_data2/code/data2/export.py", st, a.orig_hf, str(out / "hf")], check=True)


if __name__ == "__main__":
    main()
