#!/bin/bash
# rs_then_base.sh (2026-12-18): rejection sampling with the served r1 model (fixed maths scorer), then the base-merge plain-chat baseline.
L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp; PY=/opt/omni-tide-20261102/.venv/bin/python; cd /opt/think
$PY rs_think.py data/rs_r1.jsonl > data/rs_r1.log 2>&1; say "r1: rejection sampling (restart, fixed maths scorer) rc=$? rows $(wc -l < data/rs_r1.jsonl)"
/opt/epode_vllm/serve.sh stop
EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/h200_run/merges/ramp_steep_34000.pt && $PY eval_think.py evals/base_nothink.json nothink >> evals/base_nothink.log 2>&1; say "base nothink eval rc=$?"
/opt/epode_vllm/serve.sh stop; say "rs_then_base done"
