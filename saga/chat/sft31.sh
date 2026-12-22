#!/bin/bash
# Saga Chat SFT v3.1 (2026-11-27; Chat v3 training approved). SFT v3 = best instruction
# following so far (IFEval 57.9, loops 83, at-cap 15.2%) but MMLU 55.4 -> 54.2, GSM8K 73.6 -> 70.8, HumanEval 60 -> 50 / 164 (TODO-
# comment loops in completion mode). Same data, init (x24q + END / think rows, F3) and recipe as SFT v3, two changes:
#  * replay stream replay_v31.u32: the pretraining replay + 59,923 completion-shaped Python functions (signature + docstring + body,
#    from the verified, decontaminated distillation solutions; make_replay_v31.py) -- HumanEval-shaped text the chat data lacks
#  * replay share 0.15 -> 0.25 (more plain pretraining text in each step: less drift of the knowledge the MC benchmarks score)
# Starts after the soup grid (GRID_DONE); then the v3 evaluation; the soup grid's pick logic can be re-run with it afterwards.
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; D=$S/data; M=$D/mix; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev; LG=$L/logs/sft31.log
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python
say() { echo "$(date -u +%T) SFT31 $*" >> $LG; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
ulimit -n 524288
FIX=$L/ckpt/x24q_tokfix_end.f16.pt; ELR=1e-4
cd $RC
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
  $VP chat_eval.py judge $n sft3_x24q --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-600 >> $LG
}
SPEC="$M/v2_canto_rw_full.clean.jsonl=2,$M/v2_canto_if_full.clean.jsonl=2,$M/v2_canto_hon.clean.jsonl=2,$M/v2_canto_mathcode.clean.jsonl=1,$M/v3_canto_if3_new.clean.jsonl=2,$M/v3_canto_if3_long.clean.jsonl=2,$M/v4_canto_rlvr.noleak.jsonl=2,$M/mcq.clean.jsonl=1,$M/teacher_if.jsonl=2"
for t in math_worked code_kod code_sol if_follow multistep sem_nli items_qa items_daily items_cs items_scimcq items_logic; do SPEC="$SPEC,$M/v5_distill_$t.sel.jsonl=1"; done
# 2026-11-27: + recovered other-language IF replies (IFEval-verified, decontaminated) and the N3 chat distillation (hard IF, other-language IF,
# two-turn conversations; all constraints IFEval-verified, decontaminated)
for f in v5_if_lang.clean v6_n3_ifhard.clean v6_n3_iflang.clean v6_n3_mt.clean; do [ -s $M/$f.jsonl ] && SPEC="$SPEC,$M/$f.jsonl=1"; done
[ -s $D/pack_v31/meta.json ] || $PY pack_sft.py --kind saga7b --spec "$SPEC" --out $D/pack_v31 --replay $D/replay_v31.u32 --replay-share 0.25 --seq 4096 | grep -E "PACKED|SRC replay" >> $LG
ROWS=$($PY -c "import json; print(json.load(open('$D/pack_v31/meta.json'))['rows'])"); STEPS=$(( (ROWS + 63) / 64 ))
say "pack v3.1: $ROWS rows -> $STEPS steps (replay_v31, share 0.25)"
until grep -q GRID_DONE $L/logs/soup_grid.log 2>/dev/null; do sleep 60; done

n=sft31_x24q; cd $RC
[ -n "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ] || $PY train_chat.py --kind saga7b --init $FIX --data $D/pack_v31 --out $S/runs/$n --steps $STEPS \
  --micro 4 --accum 16 --lr 1e-4 --emb-lr $ELR --warmup 20 --save-every $STEPS --val-every $(( STEPS / 4 )) > $S/logs/$n.log 2>&1
ck=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ck" ] || { say "SFT v3.1 FAIL: $(grep -E 'Error|Traceback' $S/logs/$n.log | tail -1 | cut -c1-150)"; exit 1; }
say "$n trained: $(grep val_loss $S/logs/$n.log | tail -1 | cut -c1-120)"
EVAL $n $ck
say SFT31_DONE
