#!/bin/bash
# [round 2, from v3m+ (DPO v3m + N4 maths / code SFT); GSM-style maths + verified code; build_dpo4.py] Saga Chat DPO v3m (2026-11-27, MMLU etc. recovered afterwards by weight averaging + nonreg).
# Replaces the general DPO v3 of sft3_dpo3.sh (stopped after SFT3_DONE). From SFT v3 (sft3_x24q):
#  1. prompts with programmatic checkers: 8,000 maths (gold answer) + 4,000 KodCode (tests), decontaminated, not trained in SFT v3
#  2. on-policy: 6 samples each from SFT v3 (T 0.8) -> Math-Verify / unit tests -> chosen = shortest correct reply that ended by
#     itself, rejected = the model's own wrong reply (judge_dpo3m.py)
#  3. + up to 4,000 anti-loop pairs (greedy_loop_pairs.py: greedy SFT v3 reply that loops / hits the cap vs the verified teacher
#     reply) on the hard-IF / other-language / IF prompts, to keep the IFEval gain
#  4. train_dpo.py: APO-zero beta 0.2 + chosen NLL 0.5 (stronger than v2's 0.2: maths / code need the correct reply learned, not
#     only ranked) + unlikelihood 0.5 on looping rejected spans; lr 1e-5, 2 epochs
#  5. the v3 evaluation (IFEval / loops / stop, avg8 / MMLU / MMLU-Pro, GSM8K / HE / HE+ / MBPP / MBPP+ with END as stop,
#     chat suites + pairwise vs SFT v3)
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; D=$S/data; M=$D/mix; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev; LG=$L/logs/dpo4.log
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python; CPU="taskset -c 86-171,258-343"
say() { echo "$(date -u +%T) DPO4 $*" >> $LG; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
ulimit -n 524288
until grep -q V3MP_DONE $L/logs/v3mplus.log 2>/dev/null; do sleep 60; done
B=v3mp_x24q; ckb=$(ls -t $S/runs/$B/step_*.pt | head -1); X=$D/dpo/v4; mkdir -p $X
say "start from $B ($ckb)"
[ -s $X/prompts.jsonl ] || $CPU python3 $L/code/build_dpo4.py $X/prompts.jsonl >> $LG 2>&1
cd $RC
if [ ! -s $X/samples.jsonl ]; then   # 3 instances (each CPU-bound at ~30% GPU), started one after another so vLLM profiling is stable
  for k in 0 1 2; do
    PYTHONPATH=$S/vplug:$PYTHONPATH $VP $L/code/sample_dpo3m.py $S/hfx/$B $X/prompts.jsonl $X/samples.s$k.jsonl --n 6 --util 0.28 --shard $k/3 > $X/sample.s$k.log 2>&1 &
    until grep -aq "Processed prompts" $X/sample.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
  done
  wait; cat $X/samples.s0.jsonl $X/samples.s1.jsonl $X/samples.s2.jsonl > $X/samples.jsonl
fi
grep -q . $X/samples.jsonl || { say "sampling failed"; exit 1; }
[ -s $X/pairs_mc.jsonl ] || $CPU $VP $L/code/judge_dpo3m.py $X/samples.jsonl $X/pairs_mc.jsonl 2>&1 | grep DPO4_PAIRS >> $LG
[ -s $X/loop.jsonl ] || PYTHONPATH=$S/vplug:$PYTHONPATH $VP greedy_loop_pairs.py $S/hfx/$B $X/loop.jsonl \
    $M/v6_n3_ifhard.clean.jsonl $M/v6_n3_iflang.clean.jsonl $M/v5_distill_if_follow.sel.jsonl --max 4000 >> $LG 2>&1
python3 - $X <<'PYM' >> $LG
import json, random, sys
X = sys.argv[1]; rows = [l for f in ('pairs_mc.jsonl', 'loop.jsonl') for l in open(f'{X}/{f}')]
random.Random(27).shuffle(rows); open(f'{X}/pairs.jsonl', 'w').writelines(rows)
from collections import Counter
print('PAIRS_V4', len(rows), dict(Counter(json.loads(l).get('src') for l in rows)))
PYM
n=dpo4_x24q; cd $RC
[ -n "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ckb --pairs $X/pairs.jsonl --out $S/runs/$n --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$n.log 2>&1
ckd=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ckd" ] || { say "DPO v3m FAIL: $(tail -3 $S/logs/$n.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$n trained: $(grep '"step"' $S/logs/$n.log | tail -1 | cut -c1-200)"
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
  # chat suites (MT-Bench 80 two-turn, empathy, rewrite; chat_eval.py), judge Qwen3.8-27B FP8 (not a teacher of this data):
  # absolute 1-10 score + pairwise vs dpo2 (both orders)
  cd $RC; J=/opt/saga_loop/dl/qwen38_27b_fp8
  PYTHONPATH=$S/vplug:$PYTHONPATH $VP chat_eval.py gen $n $S/hfx/$n --epode saga7b --util 0.5 >> $LG 2>&1
  $VP chat_eval.py score $n --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
  $VP chat_eval.py judge $n dpo3m_x24q --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-600 >> $LG
}
EVAL $n $ckd
say DPO4_DONE
