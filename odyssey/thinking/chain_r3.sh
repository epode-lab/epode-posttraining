#!/bin/bash
# chain_r3.sh (2026-12-18): r3 = self-distilled thinking SFT with the think-token fix: build -> stop server -> free disk -> train -> serve -> eval.
set -u; L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/opt/omni-tide-20261102/.venv/bin/python; cd /opt/think
$PY build_ds.py data/sft_r3.jsonl 0.15 data/ds_base_part0.jsonl data/ds_base.jsonl > data/sft_r3.report 2>&1; say "r3: data built: $(grep dropped data/sft_r3.report) $(tail -1 data/sft_r3.report)"
/opt/epode_vllm/serve.sh stop 2>/dev/null
rm -f runs/r2ds/step_00063.pt && echo "$(date -u +%FT%TZ) deleted /opt/think/runs/r2ds/step_00063.pt (round-2 self-distilled SFT whose think end token never fired; my own; disk needed)" >> DELETION_LOG.txt
TOK=$(tail -1 data/sft_r3.report | awk '{print $NF}'); FS=$((TOK / 131072)); say "r3: training $FS steps from the base merge"
$PY train_think.py --ckpt /opt/h200_run/merges/ramp_steep_34000.pt --data data/sft_r3.jsonl --out runs/r3 --lr 1e-5 --emb-lr 5e-6 --think-lr 1e-4 \
  --epochs 1 --warmup 10 --step-tok 131072 --micro-tok 8192 --save 100000 > runs/r3.out 2>&1; say "r3: training rc=$?"
CK=$(ls -t runs/r3/step_*.pt | head -1); [ -n "$CK" ] || { say "r3: no save"; exit 1; }
rm -rf /opt/epode_vllm/models/_opt_think_runs_r2ds_step_00063 && echo "$(date -u +%FT%TZ) deleted /opt/epode_vllm/models/_opt_think_runs_r2ds_step_00063 (vLLM conversion of the flawed round-2 model; disk needed)" >> DELETION_LOG.txt
EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/think/$CK || { say "r3: serve failed"; exit 1; }
$PY eval_think.py evals/r3_think.json think > evals/r3_think.log 2>&1; say "r3: greedy eval rc=$?"
EV_REP=1.05 $PY eval_think.py evals/r3_think_rep105.json think > evals/r3_think_rep105.log 2>&1; say "r3: rep1.05 eval rc=$?; server left running"
