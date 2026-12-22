#!/bin/bash
# eval_r2ds.sh: serve runs/r2ds/step_00063.pt and evaluate it greedy and with repetition penalty 1.05 (server left running).
L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp; PY=/opt/omni-tide-20261102/.venv/bin/python; cd /opt/think
EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/think/runs/r2ds/step_00063.pt || { say "r2ds: serve failed again"; exit 1; }
$PY eval_think.py evals/r2ds_think.json think > evals/r2ds_think.log 2>&1; say "r2ds: greedy eval rc=$?"
EV_REP=1.05 $PY eval_think.py evals/r2ds_think_rep105.json think > evals/r2ds_think_rep105.log 2>&1; say "r2ds: rep1.05 eval rc=$?; server left running"
