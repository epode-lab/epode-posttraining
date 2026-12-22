#!/bin/bash
# [v3m-c, 2026-11-28: same as v3m+ but the maths is N5 (concise plain-text steps, verified) instead of N4 (long LaTeX
# write-ups that cost chat GSM8K 70.9 -> 66.0); code = N1 test-verified + N4 test-verified, no fenced completion turns]
# Saga Chat v3m+ (2026-11-27; Chat v3 training approved).
# Continued SFT from DPO v3m (IFEval 59.2, at-cap 13.7%, loops 77) on the N4 verified maths / code distillation, with a retention
# slice of the instruction-following / chat data so the IFEval gains stay, and the completion-shaped code replay:
#   N4: grade-school maths (Math-Verify-checked), MATH-level maths, KodCode solutions that pass their unit tests (2 passes),
#       completion-style "complete this function" turns built from those solutions
#   retention (0.3 pass each): hard-IF / other-language IF / two-turn N3 rows, verified IF rows, v2 general chat
#   replay_v31 (pretraining text + 60k completion-shaped Python functions), share 0.25
# lr 3e-5 (gentle: the model is already tuned), emb-lr 3e-5, warmup 20, one pass; then the v3 evaluation (code with END as stop).
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; D=$S/data; M=$D/mix; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev; LG=$L/logs/v3mc.log
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python
say() { echo "$(date -u +%T) V3MC $*" >> $LG; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
ulimit -n 524288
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
  # chat-mode GSM8K (diagnostic: the completion-mode harness misses chat-style maths gains / losses)
  cd $RC; HF_HOME=/opt/hf17 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_MOE_FP16=0 PYTHONPATH=$S/vplug:$R:$RC \
    $VP $L/code/gsm_chat.py $n $S/hfx/$n 2>&1 | grep GSM_CHAT >> $LG
}

until grep -q N5_DONE $L/logs/gen_n5.log 2>/dev/null; do sleep 60; done
say "N5: $(grep -E "VERIFY_N4|N5_STYLE" $L/logs/gen_n5.log | tr '\n' ' ' | cut -c1-400)"
INIT=$(ls -t $S/runs/dpo3m_x24q/step_*.pt | head -1)
SPEC="$M/v8_n5_gsm.clean.jsonl=1,$M/v8_n5_math.clean.jsonl=1,$M/v7_n4_code.clean.jsonl=2"
SPEC="$SPEC,$M/v7_n1code_pass.jsonl=1,$M/v5_distill_code_sol.sel.jsonl=1,$M/v5_distill_multistep.sel.jsonl=0.5"   # N1 code re-verified by its tests
for f in v6_n3_ifhard.clean v6_n3_iflang.clean v6_n3_mt.clean v5_distill_if_follow.sel v2_canto_rw_full.clean v5_distill_items_qa.sel; do SPEC="$SPEC,$M/$f.jsonl=0.3"; done
cd $RC; rm -rf $D/pack_v3mc $D/pack_v3mc_val
$PY pack_sft.py --kind saga7b --spec "$SPEC" --out $D/pack_v3mc --replay $D/replay_v31.u32 --replay-share 0.25 --seq 4096 | grep -E "PACKED|SRC" >> $LG
ROWS=$($PY -c "import json; print(json.load(open('$D/pack_v3mc/meta.json'))['rows'])"); STEPS=$(( (ROWS + 63) / 64 ))
say "pack: $ROWS rows -> $STEPS steps; init $INIT"
n=v3mc_x24q
[ -n "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ] || $PY train_chat.py --kind saga7b --init $INIT --data $D/pack_v3mc --out $S/runs/$n --steps $STEPS \
  --micro 4 --accum 16 --lr 3e-5 --emb-lr 3e-5 --warmup 20 --save-every $STEPS --val-every $(( STEPS / 4 )) > $S/logs/$n.log 2>&1
ck=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ck" ] || { say "FAIL: $(grep -E 'Error|Traceback' $S/logs/$n.log | tail -1 | cut -c1-150)"; exit 1; }
say "$n trained: $(grep val_loss $S/logs/$n.log | tail -1 | cut -c1-120)"
EVAL $n $ck
say V3MC_DONE
