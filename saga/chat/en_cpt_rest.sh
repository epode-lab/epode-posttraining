#!/bin/bash
# [continuation, 2026-11-27 08:15: running the special-token test before E3] Distillation CPT ablations (2026-11-27; no pause of N2).
# Starts when the English 500M generation and its cleaning are finished (CLEAN_EN500_DONE). Same trainer, environment and flags as
# k_fast2.sh (train_text13_experiment.py, optimized24 settings, micro 16 x accum 16, seq 4096, init x24q, fresh optimizers), but
# short runs at low LR, because KFAST2 at 1e-4 regressed GSM8K / HumanEval:
#   E1  50% distill / 50% mid41 replay, LR 3e-5     E2  70% / 30%, LR 3e-5     E3  50% / 50%, LR 1e-5
# 400 steps each (0.42B tokens), warmup 40, linear decay to 0; emb / flat / router-bias LRs scaled by the same factor as k_fast2.
# Each run gives two candidates: final and soup (1/2 final + 1/2 x24q). All are evaluated with ev_base.sh (the full base
# harness) against x24q re-measured now, and nonreg.py decides: the qualifying candidate with the highest aggregate wins, else x24q.
# Written to $L/en_cpt_decision.txt (name + checkpoint path); per-candidate lines in $L/logs/en_cpt.log.
source /opt/saga_loop/code/env.sh
B=/opt/b300-deepopt-20261120-0830; LG=$L/logs/en_cpt.log; STEPS=${STEPS:-400}
say() { echo "$(date -u +%T) ENCPT $*" >> $LG; }   # no logmd: /workspace can hang (geesefs)
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do      # orphaned vLLM engines from the generators
  [ "$(ps -o ppid= -p $p | tr -d ' ')" = 1 ] && ps -o args= -p $p | grep -q EngineCore && kill $p; done; sleep 10
EV() {   # as k_fast2.sh
  bash $L/code/ev_base.sh $1 $2 0 > $L/logs/evbase_$1.log 2>&1
  python3 - $L/eval/base_$1 <<'PY2'
import json, sys, glob
O = sys.argv[1]; s = json.load(open(f'{O}/summary.json'))
f = (glob.glob(f'{O}/gen/**/humaneval.samples.jsonl', recursive=True) + [None])[0]
if f:
    def comp(x):
        v = x['resps']; v = json.loads(v) if isinstance(v, str) else v
        while isinstance(v, list): v = v[0]
        return str(v)
    r = [json.loads(l) for l in open(f)]; s['he_pass_only'] = sum(comp(x).strip() == 'pass' for x in r)
for k, v in list(s.items()):        # nonreg.py compares numbers only: dict metrics (mmlu_pro, the 8 avg8 tasks) -> acc_norm or acc
    if isinstance(v, dict): s[k] = v.get('acc_norm', v.get('acc'))
json.dump(s, open(f'{O}/summary.json', 'w'), indent=1)
PY2
  say "EVAL $1 $(cut -c1-400 $L/eval/base_$1/summary.json | tr -d '\n ' | cut -c1-400)"
}
say "continue (reordered: special-token test ran before E3): E2 candidates, E3"
[ -s $L/eval/base_x24q_ref/summary.json ] || EV x24q_ref /opt/t18ev/final27/ckpt/x24q.f16.pt
export PYTHONPATH=$B:$B/kern:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/.inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2 KF_PROFILE_AT=0 KF_VAL_EVERY=100 KF_VAL_DOCS=150 KF_STEP_AUDIT=1
export KF_FP8_MOE=1 KF_FP8_PACK_TUNING_MAP=$B/results/fp8_pack_8_16_24_map.json KF_SPLIT_CE=1 KF_CE_TILE=2048 KF_CE_CHUNK=16384
export KF_QK_FUSED=1 KF_QK_ROUND_NORM=0 KF_QK_ROUND_GRAD=0 KF_ROUTE_TUNE=1 KF_SWIGLU_TUNE=1 KF_FAST_RESUME=1
export KF_MICRO_SCHEDULE=24,24,24,24,24,24,24,24,24,24,16 KF_FP8_BWD_RECOMPUTE=1 KF_FP8_BWD_RECOMPUTE24_REPORT=$B/results/fp8_bwd_recompute24.json
export KF_FP8_BWD_RECOMPUTE24_SHA256=eeba34af89c03b4467d0b559b2ec0f4abe2850afe1ca711199b3fe01cb4550b9
ulimit -n 524288

mkcand() {   # final + 1/2 x24q soup from a finished run, as in the loop below
  CUDA_VISIBLE_DEVICES= $PY_TRAIN - "$1" "$2" <<'PY'
import sys, torch
src, E = sys.argv[1:]
sd = torch.load(src, map_location='cpu', mmap=True, weights_only=False)['model']
x = torch.load('/opt/t18ev/final27/ckpt/x24q.f16.pt', map_location='cpu', mmap=True, weights_only=False)
cfg = x.get('cfg')
fin = {k: (v.to(torch.float16) if v.is_floating_point() and v.dim() >= 2 else v.clone()) for k, v in sd.items()}
torch.save(dict(model=fin, cfg=cfg, step='encpt_final'), f'{E}/final.f16.pt')
soup = {k: ((0.5 * v.float() + 0.5 * x['model'][k].float()).to(fin[k].dtype) if v.is_floating_point() else v) for k, v in fin.items()}
torch.save(dict(model=soup, cfg=cfg, step='encpt_soup_half_x24q'), f'{E}/soup.f16.pt')
print('CANDIDATES_WRITTEN', len(fin))
PY
}
CANDS=" encpt_E1_final:$L/runs/encpt_E1_eval/final.f16.pt encpt_E1_soup:$L/runs/encpt_E1_eval/soup.f16.pt"
E=$L/runs/encpt_E2_eval; FIN=$L/runs/encpt_E2/$(printf 'step_%07d.pt' $STEPS)
if [ -s $FIN ]; then
  [ -s $E/soup.f16.pt ] || { cd $ROOT; mkcand $FIN $E; }
  for C in final soup; do [ -s $L/eval/base_encpt_E2_$C/summary.json ] || EV encpt_E2_$C $E/$C.f16.pt; CANDS="$CANDS encpt_E2_$C:$E/$C.f16.pt"; done
else say "E2 FAIL no final checkpoint"; fi
for RUN in "E3 0.5 1e-5"; do
  set -- $RUN; T=$1; EN=$2; LR=$3; F=$(python3 -c "print($LR/1e-4)")
  ELR=$(python3 -c "print(7.5e-5*$F)"); FLR=$(python3 -c "print(3e-5*$F)"); RLR=$(python3 -c "print(1e-3*$F)")
  OUT=$L/runs/encpt_$T; E=$L/runs/encpt_${T}_eval; mkdir -p $OUT $E
  python3 $L/code/k_mix3.py $T $STEPS $EN > $L/logs/k_mix3_$T.log 2>&1
  grep -q MIX3_WRITTEN $L/logs/k_mix3_$T.log || { say "$T mix failed: $(tail -2 $L/logs/k_mix3_$T.log | tr '\n' ' ' | cut -c1-200)"; continue; }
  say "$T train: distill $EN lr $LR (emb $ELR flat $FLR rbias $RLR) $STEPS steps; $(head -1 $L/logs/k_mix3_$T.log)"
  cd $B
  for ATT in 0 1 2; do
    $PY_TRAIN $B/train_text13_experiment.py --cfg $B/kf7b65_cfg.json --init /opt/t18ev/final27/ckpt/x24q.f16.pt --reels $L/reels_kmix3_$T \
      --mix "$(cat $L/code/k_mix3_$T.txt)" --out $OUT --steps $STEPS --micro 16 --accum 16 --lr $LR --emb-lr $ELR --router-bias-lr $RLR \
      --warmup 40 --decay-steps $((STEPS - 40)) --flat-lr $FLR --save-every $STEPS --seed 20261127 --resume >> $L/logs/encpt_$T.log 2>&1
    [ -s $OUT/$(printf 'step_%07d.pt' $STEPS) ] && break
    say "$T trainer stopped (attempt $ATT): $(grep -E 'Error|Traceback' $L/logs/encpt_$T.log | tail -1 | cut -c1-150)"; sleep 30
  done
  FIN=$OUT/$(printf 'step_%07d.pt' $STEPS); [ -s $FIN ] || { say "$T FAIL no final checkpoint"; continue; }
  cd $ROOT
  CUDA_VISIBLE_DEVICES= $PY_TRAIN - "$FIN" "$E" <<'PY'
import sys, torch
src, E = sys.argv[1:]
sd = torch.load(src, map_location='cpu', mmap=True, weights_only=False)['model']
x = torch.load('/opt/t18ev/final27/ckpt/x24q.f16.pt', map_location='cpu', mmap=True, weights_only=False)
cfg = x.get('cfg')
fin = {k: (v.to(torch.float16) if v.is_floating_point() and v.dim() >= 2 else v.clone()) for k, v in sd.items()}
torch.save(dict(model=fin, cfg=cfg, step='encpt_final'), f'{E}/final.f16.pt')
soup = {k: ((0.5 * v.float() + 0.5 * x['model'][k].float()).to(fin[k].dtype) if v.is_floating_point() else v) for k, v in fin.items()}
torch.save(dict(model=soup, cfg=cfg, step='encpt_soup_half_x24q'), f'{E}/soup.f16.pt')
print('CANDIDATES_WRITTEN', len(fin))
PY
  for C in final soup; do EV encpt_${T}_$C $E/$C.f16.pt; CANDS="$CANDS encpt_${T}_$C:$E/$C.f16.pt"; done
done
D=x24q; DP=/opt/t18ev/final27/ckpt/x24q.f16.pt; BEST=-1
for c in $CANDS; do
  N=${c%%:*}; P=${c#*:}
  if python3 $L/code/nonreg.py base_$N base_x24q_ref > $L/logs/nonreg_$N.log 2>&1; then
    S=$(python3 -c "import json;s=json.load(open('$L/eval/base_$N/summary.json'));print(sum(v for k,v in s.items() if k in ('avg8','mmlu','mmlu_pro','gsm8k_cot','minerva_math','humaneval','humaneval_plus','mbpp','mbpp_plus','cmmlu','ceval-valid') and isinstance(v,(int,float))))")
    python3 -c "import sys; sys.exit(0 if $S > $BEST else 1)" && { BEST=$S; D=$N; DP=$P; }
    say "CANDIDATE $N PASS sum=$S"
  else say "CANDIDATE $N FAIL $(tail -1 $L/logs/nonreg_$N.log | cut -c1-300)"; fi
done
echo "$D $DP" > $L/en_cpt_decision.txt
say "EN_CPT_DONE decision=$D ($DP)"
