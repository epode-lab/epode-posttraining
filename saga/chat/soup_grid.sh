#!/bin/bash
# Soup grid for Saga Chat v3 (2026-11-27. SFT v3 lifted IFEval 50 -> 57.9, loops 110 -> 83,
# at-cap 19.8% -> 15.2%, but MMLU 55.4 -> 54.2, GSM8K 73.6 -> 70.8, HumanEval 60 -> 50 / 164 (TODO-comment loops in completion
# mode). Weight interpolation toward a model that keeps those skills recovers them (CPT soups did the same for MMLU / HE).
# Candidates (all from x24q, same tokenizer / special-token rows trained):
#   {sft3_x24q, dpo3m_x24q} x {F3 (tf_x24q_F3: SFT v2 data, 180 steps), x24q base} x alpha (share of the newer model) {0.7, 0.5}
# Evaluated with the v3 evaluation (two at a time to fill the GPU); the pick: no metric below the best of F3 / dpo2 / sft3 beyond
# noise on the knowledge / maths / code metrics, then the highest IFEval + lowest at-cap; written to soup_grid_decision.txt.
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; D=$S/data; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev; LG=$L/logs/soup_grid.log
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python
say() { echo "$(date -u +%T) GRID $*" >> $LG; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
until grep -q "DPO3M_DONE\|DPO v3m FAIL" $L/logs/dpo3m.log 2>/dev/null; do sleep 60; done
G=$S/runs/grid; mkdir -p $G
ck() { case $1 in x24q) echo /opt/t18ev/final27/ckpt/x24q.f16.pt;; *) ls -t $S/runs/$1/step_*.pt 2>/dev/null | head -1;; esac; }
mk() {   # mk NAME A B ALPHA : ALPHA*A + (1-ALPHA)*B, written as a train_chat-style checkpoint
  [ -s $G/$1.pt ] && return
  CUDA_VISIBLE_DEVICES= taskset -c 86-171 $PY - "$(ck $2)" "$(ck $3)" $4 $G/$1.pt <<'PYS' >> $LG 2>&1
import sys, torch
a, b, al, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
A = torch.load(a, map_location='cpu', mmap=True, weights_only=False); B = torch.load(b, map_location='cpu', mmap=True, weights_only=False)
ma = A['model'] if 'model' in A else A; mb = B['model'] if 'model' in B else B
assert set(ma) == set(mb), (len(set(ma) ^ set(mb)), list(set(ma) ^ set(mb))[:5])
m = {k: ((al * v.float() + (1 - al) * mb[k].float()).to(v.dtype) if v.is_floating_point() else v) for k, v in ma.items()}
o = dict(A) if isinstance(A, dict) and 'model' in A else {}; o['model'] = m
torch.save(o, out); print('SOUP_WRITTEN', out, al)
PYS
}
EVAL() {   # the v2 evaluation + real-output stop check; appends a row to eval/rows.jsonl
  local n=$1 ck=$2 o=$S/eval/$1; mkdir -p $o; rm -rf $S/hfx/$n; cd $RC; $PY export_small.py saga7b $ck $S/hfx/$n > $o/export.log 2>&1
  ( cd $R; $PY $R/fast_mc.py --ckpt $ck --out $o/mc.json --budget 65536 > $o/mc.log 2>&1 ) &
  ( cd $R; EPODE_EOS=0,9 EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $ck --out $o/genA --mem-frac 0.10 \
      --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $o/genA.log 2>&1 < /dev/null ) &
  VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP -m lm_eval --model vllm \
    --model_args "pretrained=$S/hfx/$n,dtype=bfloat16,gpu_memory_utilization=0.16,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN,enforce_eager=True" \
    --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $o/ifeval > $o/ifeval.log 2>&1
  wait
  say "loops $n: $(python3 $S/loopcat.py "$o/ifeval/*/samples_ifeval*.jsonl" | head -1)"
  say "stop $n: $(cd $S/eval && $PY $L/code/endstat.py $n 2>&1 | tail -1)"
  $PY - $o $n <<'PYR' >> $S/eval/rows.jsonl
import glob, json, os, sys
o, n = sys.argv[1:3]; row = {'name': n}
if os.path.exists(f'{o}/mc.json'):
    m = json.load(open(f'{o}/mc.json')); row.update(avg8=m.get('avg8'), mmlu=m['mmlu']['acc'], mmlu_pro=m['leaderboard_mmlu_pro']['acc'])
for t, k, nm in (('gsm8k_cot', 'exact_match,strict-match', 'gsm8k'), ('humaneval', 'pass@1,create_test', 'humaneval'),
                 ('humaneval_plus', 'pass@1,create_test', 'humaneval_plus'), ('mbpp', 'pass_at_1,none', 'mbpp'), ('mbpp_plus', 'pass_at_1,none', 'mbpp_plus')):
    p = f'{o}/genA/{t}.json'
    if os.path.exists(p): row[nm] = round(100 * json.load(open(p))['results'][t][k], 2)
f = sorted(glob.glob(f'{o}/ifeval/**/results_*.json', recursive=True))
if f:
    r = json.load(open(f[-1]))['results']['ifeval']
    row.update({k.split(',')[0]: round(100 * v, 2) for k, v in r.items() if k.endswith(',none') and 'stderr' not in k})
print(json.dumps(row))
PYR
  say "row $(tail -1 $S/eval/rows.jsonl)"
}

CANDS=""
for N in sft3_x24q dpo3m_x24q; do
  [ -n "$(ck $N)" ] || continue
  for P in tf_x24q_F3 x24q; do for A in 0.7 0.5; do
    c=g_${N%%_x24q}_${P/tf_x24q_/}_$A; mk $c $N $P $A; [ -s $G/$c.pt ] && CANDS="$CANDS $c"; done; done
done
say "candidates:$CANDS"
set -- $CANDS
while [ $# -gt 0 ]; do
  ( EVAL $1 $G/$1.pt ) & p1=$!
  if [ $# -gt 1 ]; then sleep 120; ( EVAL $2 $G/$2.pt ) & p2=$!; wait $p2; fi
  wait $p1; shift 2 2>/dev/null || shift $#
done
python3 - <<'PYD' >> $LG
import json
rows = {}
for l in open('/opt/saga_chat/eval/rows.jsonl'):
    r = json.loads(l); rows[r['name']] = r
ref = {k: max(rows[n].get(k, -1) for n in ('tf_x24q_F3', 'dpo2', 'sft3_x24q') if n in rows) for k in ('avg8', 'mmlu', 'mmlu_pro', 'gsm8k', 'humaneval', 'humaneval_plus', 'mbpp', 'mbpp_plus')}
TOL = dict(avg8=0.3, mmlu=0.3, mmlu_pro=0.5, gsm8k=1.5, humaneval=2, humaneval_plus=2, mbpp=2, mbpp_plus=2)
c = [n for n in rows if n.startswith('g_') or n in ('sft3_x24q', 'dpo3m_x24q', 'tf_x24q_F3')]
ok = [n for n in c if all(rows[n].get(k, -1) >= ref[k] - TOL[k] for k in TOL)]
score = lambda n: rows[n].get('prompt_level_strict_acc', 0) + 0.5 * rows[n].get('inst_level_strict_acc', 0)
best = max(ok, key=score) if ok else max(c, key=lambda n: sum(rows[n].get(k, 0) for k in TOL) + score(n))
print('GRID_REF', json.dumps(ref)); print('GRID_PASS', ok)
for n in sorted(c): print('GRID_ROW', json.dumps({k: rows[n].get(k) for k in ['name'] + list(TOL) + ['prompt_level_strict_acc', 'inst_level_strict_acc']}))
open('/opt/saga_loop/soup_grid_decision.txt', 'w').write(best + '\n'); print('GRID_DECISION', best, 'passes_all' if ok else 'NONE_PASSES_best_aggregate')
PYD
say GRID_DONE
