#!/bin/bash
# chain_r2.sh (2026-12-18): round 2 of the thinking model, end to end: wait for round-1 rejection sampling -> build sft_r2 ->
# wait for the GPU (base baseline eval) -> train from the base merge -> serve the final save -> evaluate greedy and with
# repetition penalty 1.05 -> stop the server.
set -u; L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/opt/omni-tide-20261102/.venv/bin/python; cd /opt/think
until grep -q "rejection sampling (restart" $L; do sleep 30; done
$PY build_r2.py data/sft_r1b.jsonl data/rs_r1.jsonl data/sft_r2.jsonl 0.5 > data/sft_r2.report 2>&1; say "r2: data built: $(tail -1 data/sft_r2.report)"
until grep -q "rs_then_base done" $L; do sleep 30; done
if [ -f runs/r1/step_00081.pt ]; then rm -f runs/r1/step_00081.pt && echo "$(date -u +%FT%TZ) deleted /opt/think/runs/r1/step_00081.pt (round-1 half-way save, my own; final step_00161 kept)" >> DELETION_LOG.txt; fi
TOK=$(tail -1 data/sft_r2.report | awk '{print $NF}'); FS=$((TOK / 131072)); HALF=$((FS / 2)); say "r2: training $FS steps from the base merge"
$PY train_think.py --ckpt /opt/h200_run/merges/ramp_steep_34000.pt --data data/sft_r2.jsonl --out runs/r2 --lr 1.5e-5 --emb-lr 5e-6 \
  --epochs 1 --warmup 15 --step-tok 131072 --micro-tok 8192 --save $HALF > runs/r2.out 2>&1; say "r2: training rc=$?"
CK=runs/r2/step_$(printf %05d $FS).pt; [ -f $CK ] || { say "r2: missing $CK"; exit 1; }
EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/think/$CK || { say "r2: serve failed"; exit 1; }
$PY eval_think.py evals/r2_think.json think > evals/r2_think.log 2>&1; say "r2: greedy eval rc=$?"
EV_REP=1.05 $PY eval_think.py evals/r2_think_rep105.json think > evals/r2_think_rep105.log 2>&1; say "r2: rep1.05 eval rc=$?"
touch /opt/think/R2_SERVER_UP; say "r2: done; server left running for round-3 sampling"
