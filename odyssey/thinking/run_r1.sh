#!/bin/bash
# run_r1.sh (2026-12-18): thinking-model SFT round 1 on the best merge (ramp_steep_34000), 1 epoch of sft_r1 (21.2M tokens).
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/think && exec /opt/omni-tide-20261102/.venv/bin/python train_think.py --ckpt /opt/h200_run/merges/ramp_steep_34000.pt \
  --data data/sft_r1.jsonl --out runs/r1 --lr 1.5e-5 --emb-lr 5e-6 --epochs 1 --warmup 15 --step-tok 131072 --micro-tok 8192 --save 81
