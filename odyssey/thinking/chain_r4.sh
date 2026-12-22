#!/bin/bash
# chain_r4.sh (2026-12-18): r4 = r3 data with plain-text <think> ... </think> tags (no new token embeddings to learn).
set -u; L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/opt/omni-tide-20261102/.venv/bin/python; cd /opt/think
TAGS=text $PY build_ds.py data/sft_r4.jsonl 0.15 data/ds_base_part0.jsonl data/ds_base.jsonl > data/sft_r4.report 2>&1; say "r4: data built: $(tail -1 data/sft_r4.report)"
/opt/epode_vllm/serve.sh stop 2>/dev/null
[ -d /opt/epode_vllm/models/merges_ramp_steep_34000 ] && rm -rf /opt/epode_vllm/models/merges_ramp_steep_34000 && echo "$(date -u +%FT%TZ) deleted /opt/epode_vllm/models/merges_ramp_steep_34000 (vLLM conversion of the base merge; regenerable from /opt/h200_run/merges/ramp_steep_34000.pt; disk needed)" >> DELETION_LOG.txt
TOK=$(tail -1 data/sft_r4.report | awk '{print $NF}'); FS=$((TOK / 131072)); say "r4: training $FS steps from the base merge"
$PY train_think.py --ckpt /opt/h200_run/merges/ramp_steep_34000.pt --data data/sft_r4.jsonl --out runs/r4 --lr 1e-5 --emb-lr 5e-6 --think-lr 5e-6 \
  --epochs 1 --warmup 10 --step-tok 131072 --micro-tok 8192 --save 100000 > runs/r4.out 2>&1; say "r4: training rc=$?"
CK=$(ls -t runs/r4/step_*.pt | head -1); [ -n "$CK" ] || { say "r4: no save"; exit 1; }
rm -rf /opt/epode_vllm/models/_opt_think_runs_r3_step_00062 && echo "$(date -u +%FT%TZ) deleted /opt/epode_vllm/models/_opt_think_runs_r3_step_00062 (vLLM conversion of r3; r3 .pt kept; disk needed)" >> DELETION_LOG.txt
EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/think/$CK || { say "r4: serve failed"; exit 1; }
EV_TAGS=text $PY eval_think.py evals/r4_think.json think > evals/r4_think.log 2>&1; say "r4: greedy eval rc=$?"
EV_TAGS=text EV_REP=1.05 $PY eval_think.py evals/r4_think_rep105.json think > evals/r4_think_rep105.log 2>&1; say "r4: rep1.05 eval rc=$?; server left running"
