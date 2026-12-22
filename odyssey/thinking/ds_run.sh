#!/bin/bash
# ds_run.sh (2026-12-18): serve the base merge and run the self-distillation sampler.
L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp; cd /opt/think
while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{exit !($1 > 5000)}'; do sleep 5; done
EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/h200_run/merges/ramp_steep_34000.pt || { say "ds: serve failed"; exit 1; }
/opt/omni-tide-20261102/.venv/bin/python distill_base.py data/ds_base.jsonl > data/ds_base.log 2>&1; say "ds: distillation rc=$? rows $(wc -l < data/ds_base.jsonl)"
