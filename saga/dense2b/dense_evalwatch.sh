#!/bin/bash
# Evaluate every new checkpoint of the 2B dense distillation while it trains (same GPU): avg8 / MMLU / MMLU-Pro (fast_mc) and
# GSM8K + HumanEval / HE+ (fulleval7b), all with the dense config. Rows go to /opt/saga_chat/eval/dense2b_rows.jsonl.
source /opt/saga_loop/code/env.sh
R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev; S=/opt/saga_chat; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused EPODE_SAGA_CFG=kf2b_dense_cfg.json
RUN=${1:-/opt/saga_chat/runs/dense2b/kd}; ROWS=$S/eval/dense2b_rows.jsonl; LG=/opt/saga_loop/logs/dense2b.log
say() { echo "$(date -u +%T) D2B $*" >> $LG; }
ev() {   # name ckpt
  local n=$1 ck=$2 o=$S/eval/$1; mkdir -p $o
  ( cd $R; $PY $R/fast_mc.py --ckpt $ck --out $o/mc.json --budget 65536 > $o/mc.log 2>&1 ) &
  ( cd $R; EPODE_EOS=0,9 EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $ck --out $o/genA --mem-frac 0.10 \
      --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 > $o/genA.log 2>&1 < /dev/null ) &
  wait
  $PY - $o $n <<'PYR' >> $ROWS
import json, os, sys
o, n = sys.argv[1:3]; row = {'name': n}
if os.path.exists(f'{o}/mc.json'):
    m = json.load(open(f'{o}/mc.json')); row.update(avg8=m.get('avg8'), mmlu=m['mmlu']['acc'], mmlu_pro=m['leaderboard_mmlu_pro']['acc'])
for t, k, nm in (('gsm8k_cot', 'exact_match,strict-match', 'gsm8k'), ('humaneval', 'pass@1,create_test', 'humaneval'), ('humaneval_plus', 'pass@1,create_test', 'humaneval_plus')):
    p = f'{o}/genA/{t}.json'
    if os.path.exists(p): row[nm] = round(100 * json.load(open(p))['results'][t][k], 2)
print(json.dumps(row))
PYR
  say "row $(tail -1 $ROWS)"
}
[ -n "$2" ] && { ev $2 $3; exit 0; }       # one-off: dense_evalwatch.sh RUN NAME CKPT
done_list=$S/eval/dense2b_done.txt; touch $done_list
while true; do
  for ck in $(ls $RUN/step_*.pt 2>/dev/null | sort); do
    grep -qx "$ck" $done_list && continue
    sleep 60; n=dense2b_$(basename $ck .pt); say "eval $n"; ev $n $ck; echo "$ck" >> $done_list
  done
  grep -q '"event": "done"' $RUN/log.jsonl 2>/dev/null && [ -z "$(comm -23 <(ls $RUN/step_*.pt | sort) <(sort $done_list))" ] && break
  sleep 120
done
say EVALWATCH_DONE
