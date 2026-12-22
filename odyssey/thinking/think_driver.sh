#!/bin/bash
# think_driver.sh RUN_DIR FINAL_STEP TAG (2026-12-18): after a thinking-SFT run ends: serve its last save with vLLM, run the
# thinking evaluation, run rejection sampling for the next round (unless NO_RS=1), then (once) evaluate the base merge in plain chat mode.
set -u; RUN=$1; FS=$2; TAG=$3; L=/opt/think/think_driver.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp; PY=/opt/omni-tide-20261102/.venv/bin/python
CK=$RUN/step_$(printf %05d $FS).pt
until grep -q '"done"' $RUN/log.jsonl 2>/dev/null; do pgrep -f "train_think.py.*--out runs/$(basename $RUN)( |$)" > /dev/null || { [ -f $CK ] || { say "$TAG: trainer gone without $CK"; exit 1; }; break; }; sleep 30; done
say "$TAG: training done, serving $CK"
EV_SEQS=512 /opt/epode_vllm/serve.sh start $CK || { say "$TAG: serve failed"; exit 1; }
cd /opt/think && $PY eval_think.py evals/${TAG}_think.json think >> evals/${TAG}_think.log 2>&1; say "$TAG: think eval rc=$?"
if [ "${NO_RS:-0}" != 1 ]; then $PY rs_think.py data/rs_${TAG}.jsonl >> data/rs_${TAG}.log 2>&1; say "$TAG: rejection sampling rc=$? rows $(wc -l < data/rs_${TAG}.jsonl)"; fi
/opt/epode_vllm/serve.sh stop
if [ ! -f evals/base_nothink.json ]; then
  EV_SEQS=512 /opt/epode_vllm/serve.sh start /opt/h200_run/merges/ramp_steep_34000.pt && $PY eval_think.py evals/base_nothink.json nothink >> evals/base_nothink.log 2>&1; say "base nothink eval rc=$?"
  /opt/epode_vllm/serve.sh stop
fi
say "$TAG: driver done"
