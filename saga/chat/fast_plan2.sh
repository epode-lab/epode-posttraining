#!/bin/bash
# [v2: waits for finish_e2final.sh so two evals never share the GPU memory] Faster schedule (2026-11-27 ~09:10:
#  1. E2 candidates (final, 1/2 x24q soup) evaluated with ev_fast.sh (parallel tasks, ~10 min each instead of ~30)
#  2. the special-token test from x24q (tokfix_x24q.sh)
#  3. instead of training E3 (lr 1e-5, ~65 min + evals), the 30/70 soups of E1 and E2 -- weight interpolation toward x24q is
#     the cheap equivalent of a smaller step -- evaluated with ev_fast.sh
#  4. decision over all candidates with the same nonreg gate / aggregate rule as en_cpt.sh -> EN_CPT_DONE
#     (soup_sweep.sh, already waiting, then re-checks and runs chat_tokfix.sh -> sft3_dpo3.sh)
source /opt/saga_loop/code/env.sh
LG=$L/logs/en_cpt.log; say() { echo "$(date -u +%T) ENCPT $*" >> $LG; }
POST() {   # he_pass_only + flatten, as en_cpt.sh EV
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
for k, v in list(s.items()):
    if isinstance(v, dict): s[k] = v.get('acc_norm', v.get('acc'))
json.dump(s, open(f'{O}/summary.json', 'w'), indent=1)
PY2
  say "EVAL $1 $(tr -d '\n ' < $L/eval/base_$1/summary.json | cut -c1-420)"
}
FEV() { [ -s $L/eval/base_$1/summary.json ] && grep -q he_pass_only $L/eval/base_$1/summary.json && return; bash $L/code/ev_fast.sh $1 $2 > $L/logs/evfast_$1.log 2>&1; POST $1; }
E2=$L/runs/encpt_E2_eval
say "fast schedule: E2 evals (parallel), special-token test, 30/70 soups of E1/E2 instead of E3"
until grep -q "EVAL encpt_E2_final" $LG; do sleep 20; done      # finished by finish_e2final.sh (MATH part re-run with more memory)
FEV encpt_E2_soup $E2/soup.f16.pt
bash $L/code/tokfix_x24q.sh > $L/logs/tokfix_x24q.nohup 2>&1
for T in E1 E2; do
  E=$L/runs/encpt_${T}_eval
  [ -s $E/soup30.f16.pt ] || CUDA_VISIBLE_DEVICES= $PY_TRAIN - "$E/final.f16.pt" "$E/soup30.f16.pt" <<'PY'
import sys, torch
src, out = sys.argv[1:]
f = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
x = torch.load('/opt/t18ev/final27/ckpt/x24q.f16.pt', map_location='cpu', mmap=True, weights_only=False)
m = {k: ((0.3 * v.float() + 0.7 * x['model'][k].float()).to(v.dtype) if v.is_floating_point() else v) for k, v in f['model'].items()}
torch.save(dict(model=m, cfg=x.get('cfg'), step='encpt_soup30_x24q'), out); print('SOUP30_WRITTEN')
PY
  FEV encpt_${T}_soup30 $E/soup30.f16.pt
done
D=x24q; DP=/opt/t18ev/final27/ckpt/x24q.f16.pt; BEST=-1
for T in E1 E2; do for C in final soup soup30; do
  N=encpt_${T}_$C; P=$L/runs/encpt_${T}_eval/$C.f16.pt
  [ -s $L/eval/base_$N/summary.json ] || continue
  if python3 $L/code/nonreg.py base_$N base_x24q_ref > $L/logs/nonreg_$N.log 2>&1; then
    S=$(python3 -c "import json;s=json.load(open('$L/eval/base_$N/summary.json'));print(sum(v for k,v in s.items() if k in ('avg8','mmlu','mmlu_pro','gsm8k_cot','minerva_math','humaneval','humaneval_plus','mbpp','mbpp_plus','cmmlu','ceval-valid') and isinstance(v,(int,float))))")
    python3 -c "import sys; sys.exit(0 if $S > $BEST else 1)" && { BEST=$S; D=$N; DP=$P; }
    say "CANDIDATE $N PASS sum=$S"
  else say "CANDIDATE $N FAIL $(tail -1 $L/logs/nonreg_$N.log | cut -c1-300)"; fi
done; done
echo "$D $DP" > $L/en_cpt_decision.txt
say "EN_CPT_DONE decision=$D ($DP)"
