#!/bin/bash
# chain_ds.sh (2026-12-18): self-distilled thinking model, end to end: wait for distill_base.py -> build sft_ds -> stop the base
# server -> train from the base merge (2 epochs, lr 1e-5) -> serve the final save -> evaluate greedy and with repetition penalty 1.05.
set -u; L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/opt/omni-tide-20261102/.venv/bin/python; cd /opt/think
until grep -q DS_DONE data/ds_base.log; do pgrep -f "distill_base.py data/ds_base.jsonl" > /dev/null || break; sleep 20; done
$PY build_ds.py data/sft_ds.jsonl 0.15 data/ds_base_part0.jsonl data/ds_base.jsonl > data/sft_ds.report 2>&1; say "r2ds: data built: $(tail -1 data/sft_ds.report)"
/opt/epode_vllm/serve.sh stop
if [ -f runs/r1/step_00161.pt ]; then rm -f runs/r1/step_00161.pt && echo "$(date -u +%FT%TZ) deleted /opt/think/runs/r1/step_00161.pt (round-1 thinking SFT final save, my own; it scored below the base in plain chat; disk needed)" >> DELETION_LOG.txt; fi
TOK=$(tail -1 data/sft_ds.report | awk '{print $NF}'); FS=$((2 * TOK / 131072)); say "r2ds: training $FS steps (2 epochs) from the base merge"
$PY train_think.py --ckpt /opt/h200_run/merges/ramp_steep_34000.pt --data data/sft_ds.jsonl --out runs/r2ds --lr 1e-5 --emb-lr 5e-6 \
  --epochs 2 --warmup 10 --step-tok 131072 --micro-tok 8192 --save 100000 > runs/r2ds.out 2>&1; say "r2ds: training rc=$?"
CK=$(ls -t runs/r2ds/step_*.pt | head -1); [ -n "$CK" ] || { say "r2ds: no save"; exit 1; }
EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/think/$CK || { say "r2ds: serve failed"; exit 1; }
$PY eval_think.py evals/r2ds_think.json think > evals/r2ds_think.log 2>&1; say "r2ds: greedy eval rc=$?"
EV_REP=1.05 $PY eval_think.py evals/r2ds_think_rep105.json think > evals/r2ds_think_rep105.log 2>&1; say "r2ds: rep1.05 eval rc=$?; server left running"
