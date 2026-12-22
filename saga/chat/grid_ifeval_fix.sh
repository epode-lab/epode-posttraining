#!/bin/bash
# Re-run IFEval (+ loops / stop) for grid candidates whose IFEval failed (vLLM memory-profiling assertion when two evaluations
# started together), merge into their rows, then redo the grid pick (2026-11-27). Runs after GRID_DONE, next to SFT v3.1 training.
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; LG=$L/logs/soup_grid.log; VP=/opt/vllm-venv/bin/python; PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) GRID $*" >> $LG; }
until grep -q GRID_DONE $LG 2>/dev/null && grep -q N4_DONE $L/logs/gen_n4.log 2>/dev/null; do sleep 60; done   # after N4 (GPU memory)
sleep 30
for d in $S/eval/g_*; do
  n=$(basename $d); ls $d/ifeval/*/results_*.json >/dev/null 2>&1 && continue
  [ -d $S/hfx/$n ] || continue
  for t in 1 2 3; do
    VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP -m lm_eval --model vllm \
      --model_args "pretrained=$S/hfx/$n,dtype=bfloat16,gpu_memory_utilization=0.16,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN,enforce_eager=True" \
      --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $d/ifeval > $d/ifeval.log 2>&1
    ls $d/ifeval/*/results_*.json >/dev/null 2>&1 && break; sleep 60
  done
  say "loops $n: $(python3 $S/loopcat.py "$d/ifeval/*/samples_ifeval*.jsonl" | head -1)"
  say "stop $n: $(cd $S/eval && $PY $L/code/endstat.py $n 2>&1 | tail -1)"
  python3 - $n <<'PYR' >> $S/eval/rows.jsonl
import glob, json, sys
n = sys.argv[1]; rows = {}
for l in open('/opt/saga_chat/eval/rows.jsonl'):
    r = json.loads(l); rows[r['name']] = r
row = dict(rows.get(n, {'name': n}))
f = sorted(glob.glob(f'/opt/saga_chat/eval/{n}/ifeval/**/results_*.json', recursive=True))
if f:
    r = json.load(open(f[-1]))['results']['ifeval']
    row.update({k.split(',')[0]: round(100 * v, 2) for k, v in r.items() if k.endswith(',none') and 'stderr' not in k})
print(json.dumps(row))
PYR
  say "row $(tail -1 $S/eval/rows.jsonl)"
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
open('/opt/saga_loop/soup_grid_decision.txt', 'w').write(best + '\n'); print('GRID_DECISION2', best, 'passes_all' if ok else 'NONE_PASSES_best_aggregate')
PYD
say GRID_FIX_DONE
