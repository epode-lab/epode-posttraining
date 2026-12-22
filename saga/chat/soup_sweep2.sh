#!/bin/bash
# [v2 2026-11-27: N3 chat distillation (gen_n3.sh) runs after the base decision, before the special-token test] Extra weight-average candidate before the special-token test (2026-11-27). E1's 50/50 soup kept most of the multiple-choice
# scores but missed MMLU by 0.03 (tolerance 0.3); a soup closer to x24q (30% trained + 70% x24q) of the best distillation run is
# evaluated with the same harness and the same nonreg gate. If it passes and its aggregate beats the current en_cpt decision, it
# becomes the base; then chat_tokfix.sh runs as before. Same candidate rule as en_cpt.sh / k_fast2.sh.
source /opt/saga_loop/code/env.sh
LG=$L/logs/en_cpt.log; say() { echo "$(date -u +%T) ENCPT $*" >> $LG; }
until grep -q EN_CPT_DONE $LG 2>/dev/null; do sleep 60; done
AGG="avg8 mmlu mmlu_pro gsm8k_cot minerva_math humaneval humaneval_plus mbpp mbpp_plus cmmlu ceval-valid"
agg() { python3 -c "import json,sys;s=json.load(open('$L/eval/base_$1/summary.json'));print(sum(s[k] for k in '$AGG'.split() if isinstance(s.get(k),(int,float))))" 2>/dev/null || echo -1; }
BEST=""; BS=-1
for T in E1 E2 E3; do s=$(agg encpt_${T}_soup); python3 -c "import sys;sys.exit(0 if $s > $BS else 1)" && { BS=$s; BEST=$T; }; done
[ -n "$BEST" ] || { say "SOUP30 skipped: no soup results"; bash /opt/saga_loop/distill/gen_n3.sh; exec bash $L/code/chat_tokfix.sh; }
E=$L/runs/encpt_${BEST}_eval; N=encpt_${BEST}_soup30
CUDA_VISIBLE_DEVICES= $PY_TRAIN - "$E/final.f16.pt" "$E/soup30.f16.pt" <<'PY'
import sys, torch
src, out = sys.argv[1:]
f = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
x = torch.load('/opt/t18ev/final27/ckpt/x24q.f16.pt', map_location='cpu', mmap=True, weights_only=False)
m = {k: ((0.3 * v.float() + 0.7 * x['model'][k].float()).to(v.dtype) if v.is_floating_point() else v) for k, v in f['model'].items()}
torch.save(dict(model=m, cfg=x.get('cfg'), step='encpt_soup30_x24q'), out); print('SOUP30_WRITTEN')
PY
say "SOUP30 candidate from $BEST (its 50/50 soup aggregate $BS)"
bash $L/code/ev_base.sh $N $E/soup30.f16.pt 0 > $L/logs/evbase_$N.log 2>&1
python3 - $L/eval/base_$N/summary.json <<'PY'
import json, sys
f = sys.argv[1]; s = json.load(open(f))
for k, v in list(s.items()):
    if isinstance(v, dict): s[k] = v.get('acc_norm', v.get('acc'))
json.dump(s, open(f, 'w'), indent=1)
PY
say "EVAL $N $(tr -d '\n ' < $L/eval/base_$N/summary.json | cut -c1-400)"
read DN DP < $L/en_cpt_decision.txt
DS=$( [ "$DN" = x24q ] && agg x24q_ref || agg $DN )
if python3 $L/code/nonreg.py base_$N base_x24q_ref > $L/logs/nonreg_$N.log 2>&1; then
  S=$(agg $N); say "CANDIDATE $N PASS sum=$S (current $DN sum=$DS)"
  python3 -c "import sys;sys.exit(0 if $S > $DS else 1)" && { echo "$N $E/soup30.f16.pt" > $L/en_cpt_decision.txt; say "DECISION -> $N"; }
else say "CANDIDATE $N FAIL $(tail -1 $L/logs/nonreg_$N.log | cut -c1-300)"; fi
say "SOUP30_DONE decision=$(cat $L/en_cpt_decision.txt)"
bash /opt/saga_loop/distill/gen_n3.sh; exec bash $L/code/chat_tokfix.sh
