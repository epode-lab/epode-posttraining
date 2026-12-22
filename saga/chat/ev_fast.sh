#!/bin/bash
# ev_fast.sh NAME CKPT (2026-11-27: the same base harness as ev_base.sh (same tasks, shots, budgets,
# outputs) but the generation tasks run as five parallel fulleval7b.py processes next to fast_mc instead of one after another
# (one sequential ev_base took ~30 min with the GPU mostly idle during code execution / tokenisation). Results land where
# ev_base.sh expects them (gen/summary.json merged from the parts; samples under gen/p*/), then ev_base.sh writes summary.json.
set -u; source /opt/saga_loop/code/env.sh
N=$1; CK=$2; O=$L/eval/base_$N; mkdir -p $O/gen; cd $ROOT
[ -f $O/mc.json ] || ABF_THETA_G=0 $PY_TRAIN $L/code/abf_run.py $ROOT/fast_mc.py --ckpt $CK --out $O/mc.json --budget 32768 > $O/mc.log 2>&1 &
if [ ! -f $O/gen/summary.json ]; then
  i=0
  # KV share per part: MATH (5,000 long generations) is the long pole -> most memory; at 0.09 it ran at 1.3 it/s (~65 min)
  for SPM in "0.15|gsm8k_cot:8:64" "0.40|minerva_math:4:64" "0.08|humaneval:0:64 humaneval_plus:0:64" "0.08|mbpp:3:32 mbpp_plus:3:32" "0.08|cmmlu,ceval-valid:5:32"; do
    MF=${SPM%%|*}; SP=${SPM#*|}; i=$((i+1)); mkdir -p $O/gen/p$i
    ABF_THETA_G=0 EPODE_FAST_GEN=1 HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 $PY_TRAIN $L/code/abf_run.py $ROOT/runs17/fulleval7b.py --ckpt $CK \
      --out $O/gen/p$i --mem-frac $MF --specs $SP > $O/gen/p$i.log 2>&1 &
    sleep 20
  done
fi
wait
until [ $(ls $O/gen/p*/summary.json 2>/dev/null | wc -l) -ge 5 ] || ! pgrep -f "fulleval7b.py --ckpt $CK" > /dev/null; do sleep 20; done   # parts restarted by hand
[ -f $O/gen/summary.json ] || python3 - $O/gen <<'PY'
import json, glob, sys
d = sys.argv[1]; m = {}
for f in sorted(glob.glob(f'{d}/p*/summary.json')): m.update(json.load(open(f)))
json.dump(m, open(f'{d}/summary.json', 'w'), indent=1); print('MERGED', list(m))
PY
bash $L/code/ev_base.sh $N $CK 0
