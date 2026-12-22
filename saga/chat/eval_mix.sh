#!/bin/bash
# [DPO v3m / v3m+ 50-50 soup, evaluated next to the DPO round-2 evaluation] Soup grid for Saga Chat v3 (2026-11-27. SFT v3 lifted IFEval 50 -> 57.9, loops 110 -> 83,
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
until grep -q "dpo4_x24q trained" $L/logs/dpo4.log 2>/dev/null; do sleep 30; done
sleep 300   # let the DPO round-2 evaluation start its vLLM first (profiling collisions)
EVAL g_dpo3m_v3mp_0.5 /opt/saga_chat/runs/grid/g_dpo3m_v3mp_0.5.pt
say MIX_EVAL_DONE
