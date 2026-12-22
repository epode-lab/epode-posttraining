#!/bin/bash
# Saga Chat SFT v3 + DPO v3 (2026-11-27; Chat v3 training approved.
# Starts after chat_tokfix.sh. Existing tools only (pack_sft.py, train_chat.py, rm_server.py, dpo_sample.py, dpo_pairs.py,
# greedy_loop_pairs.py, train_dpo.py, the v2 evaluation).
#  1. special tokens: F1 (emb-lr 1e-4) or F2 (1e-5) from chat_tokfix -- the one with fewer answers at the length cap among those
#     not below the other by more than noise on avg8 / MMLU / MMLU-Pro / GSM8K / HE / MBPP; init = <base>_tokfix
#  2. SFT v3 data = the v2 mix + verified distillation chat rows (conv_sft3.py -> decon_chat.py -> sel_sft3.py reward-model
#     top rows: maths 30k, code 27k, IF 25k, multistep 8k, NLI 8k); lr 1e-4, one pass, then the v2 evaluation + stop check
#  3. DPO v3 (rejected = the model's own bad replies; ~10k pairs, higher lr, 2 epochs):
#     on-policy samples of SFT v3 on 24k pool prompts (greedy + 4 at T 0.9) -> dpo_pairs.py; plus greedy anti-loop pairs on
#     distillation prompts (greedy_loop_pairs.py, teacher reply chosen when the greedy reply loops / hits the cap); <= 12k pairs;
#     APO-zero beta 0.2 + chosen NLL 0.2 + unlikelihood 0.5, lr 2e-5 (v2: 1e-5), 2 epochs; then the same evaluation.
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; D=$S/data; M=$D/mix; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev; LG=$L/logs/sft3_dpo3.log
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python
say() { echo "$(date -u +%T) SFT3 $*" >> $LG; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
ulimit -n 524288
until grep -q TOKFIX_DONE $L/logs/chat_tokfix.log 2>/dev/null && grep -q N3_FIX_DONE $L/logs/gen_n3.log 2>/dev/null && grep -q GENA_EOS_DONE $L/logs/gena_eos.log 2>/dev/null; do sleep 60; done
read BN BASE < $L/en_cpt_decision.txt; FIX=$L/ckpt/${BN}_tokfix.f16.pt
CH=$(python3 - $BN <<'PY'
import json, re, sys
bn = sys.argv[1]; rows = {}
for l in open('/opt/saga_chat/eval/rows.jsonl'):
    r = json.loads(l); rows[r['name']] = r
cap = {}
for l in open('/opt/saga_loop/logs/chat_tokfix.log'):
    m = re.search(r'stop (tf_\S+): .*at_cap=\d+ \(([\d.]+)%\)', l)
    if m: cap[m.group(1)] = float(m.group(2))
TOL = dict(avg8=0.3, mmlu=0.3, mmlu_pro=0.5, gsm8k=1.5, humaneval=2, humaneval_plus=2, mbpp=2, mbpp_plus=2)
T = [t for t in ('F1', 'F2', 'F3') if rows.get(f'tf_{bn}_{t}')]
ok = lambda a: all(rows[f'tf_{bn}_{a}'].get(k, -1) >= rows[f'tf_{bn}_{b}'].get(k, -1) - v for b in T if b != a for k, v in TOL.items())
cand = [t for t in T if ok(t)] or T
best = min(cand, key=lambda t: cap.get(f'tf_{bn}_{t}', 100.)) if cand else 'F1'
print(best, {'F1': '1e-4', 'F2': '1e-5', 'F3': '1e-4'}[best])
PY
)
read CHOSEN ELR <<< "$CH"
[ "$CHOSEN" = F3 ] && FIX=$L/ckpt/${BN}_tokfix_end.f16.pt
say "base $BN, special-token variant $CHOSEN: init $FIX, emb-lr $ELR"
# ---- SFT v3 data: reward-model selection ----
cd $RC
RM_NO_CUDNN=1 RM_PATH=$S/models/Skywork-Reward-V2-Llama-3.1-8B setsid nohup $PY rm_server.py serve --port 8300 > $S/logs/rm_server3.log 2>&1 < /dev/null &
until curl -sf -X POST <POD_IP>:8300/score -d '{"convs": [[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]]}' > /dev/null; do sleep 10; done
[ -s $M/v5_distill_items_logic.sel.jsonl ] || $PY $L/code/sel_sft3.py >> $LG 2>&1
for p in $(pgrep -f "rm_server.py serve --port 8300"); do kill $p; done; sleep 15
SPEC="$M/v2_canto_rw_full.clean.jsonl=2,$M/v2_canto_if_full.clean.jsonl=2,$M/v2_canto_hon.clean.jsonl=2,$M/v2_canto_mathcode.clean.jsonl=1,$M/v3_canto_if3_new.clean.jsonl=2,$M/v3_canto_if3_long.clean.jsonl=2,$M/v4_canto_rlvr.noleak.jsonl=2,$M/mcq.clean.jsonl=1,$M/teacher_if.jsonl=2"
for t in math_worked code_kod code_sol if_follow multistep sem_nli items_qa items_daily items_cs items_scimcq items_logic; do SPEC="$SPEC,$M/v5_distill_$t.sel.jsonl=1"; done
# 2026-11-27: + recovered other-language IF replies (IFEval-verified, decontaminated) and the N3 chat distillation (hard IF, other-language IF,
# two-turn conversations; all constraints IFEval-verified, decontaminated)
for f in v5_if_lang.clean v6_n3_ifhard.clean v6_n3_iflang.clean v6_n3_mt.clean; do [ -s $M/$f.jsonl ] && SPEC="$SPEC,$M/$f.jsonl=1"; done
rm -rf $D/pack_v3 $D/pack_v3_val
$PY pack_sft.py --kind saga7b --spec "$SPEC" --out $D/pack_v3 --replay $D/replay_saga.u32 --replay-share 0.15 --seq 4096 | grep -E "PACKED|SRC" >> $LG
ROWS=$($PY -c "import json; print(json.load(open('$D/pack_v3/meta.json'))['rows'])"); STEPS=$(( (ROWS + 63) / 64 ))
say "pack v3: $ROWS rows -> $STEPS steps"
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
  [ -s /opt/chat17/chat_eval/dpo2.jsonl ] || PYTHONPATH=$S/vplug:$PYTHONPATH $VP chat_eval.py gen dpo2 $S/hfx/dpo2 --epode saga7b --util 0.5 >> $LG 2>&1
  PYTHONPATH=$S/vplug:$PYTHONPATH $VP chat_eval.py gen $n $S/hfx/$n --epode saga7b --util 0.5 >> $LG 2>&1
  $VP chat_eval.py score $n --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
  [ -s /opt/chat17/chat_eval/score_dpo2.json ] || $VP chat_eval.py score dpo2 --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
  $VP chat_eval.py judge $n dpo2 --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-600 >> $LG
}
n3=sft3_${BN}; cd $RC
[ -n "$(ls $S/runs/$n3/step_*.pt 2>/dev/null)" ] || $PY train_chat.py --kind saga7b --init $FIX --data $D/pack_v3 --out $S/runs/$n3 --steps $STEPS \
  --micro 4 --accum 16 --lr 1e-4 --emb-lr $ELR --warmup 20 --save-every $STEPS --val-every $(( STEPS / 4 )) > $S/logs/$n3.log 2>&1
ck3=$(ls -t $S/runs/$n3/step_*.pt 2>/dev/null | head -1); [ -n "$ck3" ] || { say "SFT v3 FAIL: $(grep -E 'Error|Traceback' $S/logs/$n3.log | tail -1 | cut -c1-150)"; exit 1; }
say "$n3 trained: $(grep val_loss $S/logs/$n3.log | tail -1 | cut -c1-120)"
EVAL $n3 $ck3
say SFT3_DONE
# ---- DPO v3 pairs ----
head -24000 $D/dpo/pool.clean.jsonl > $D/dpo/pool24k.jsonl; mkdir -p $D/dpo/samples3
( cd $RC; VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP dpo_sample.py $S/hfx/$n3 $D/dpo/pool24k.jsonl $D/dpo/samples3/s3 \
    --n 4 --util 0.85 --chunk 6000 > $S/logs/dpo_sample3.log 2>&1 )
grep -q DPO_SAMPLE_DONE $S/logs/dpo_sample3.log || { say "DPO sampling failed: $(tail -2 $S/logs/dpo_sample3.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
( cd $RC; VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP greedy_loop_pairs.py $S/hfx/$n3 $D/dpo/loop3.jsonl \
    $M/v5_distill_if_follow.sel.jsonl $M/v5_distill_math_worked.sel.jsonl $M/v5_distill_code_kod.sel.jsonl $M/teacher_if.jsonl --max 4000 >> $LG 2>&1 )
cd $RC
RM_NO_CUDNN=1 RM_PATH=$S/models/Skywork-Reward-V2-Llama-3.1-8B setsid nohup $PY rm_server.py serve --port 8300 > $S/logs/rm_server3b.log 2>&1 < /dev/null &
until curl -sf -X POST <POD_IP>:8300/score -d '{"convs": [[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]]}' > /dev/null; do sleep 10; done
$PY dpo_pairs.py "$D/dpo/samples3/s3.*.jsonl" $D/dpo/pairs_v3a.jsonl --teacher $M/teacher_if.jsonl | grep -E "DPO_PAIRS" >> $LG
for p in $(pgrep -f "rm_server.py serve --port 8300"); do kill $p; done; sleep 15
python3 - $D/dpo <<'PY' >> $LG
import json, random, sys
d = sys.argv[1]; rows = [l for f in ('pairs_v3a.jsonl', 'loop3.jsonl') for l in open(f'{d}/{f}')]
random.Random(20261127).shuffle(rows); rows = rows[:12000]
open(f'{d}/pairs_v3.jsonl', 'w').writelines(rows); print('PAIRS_V3', len(rows))
PY
nd=dpo3_${BN}
[ -n "$(ls $S/runs/$nd/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ck3 --pairs $D/dpo/pairs_v3.jsonl --out $S/runs/$nd --loss apo_zero \
  --beta 0.2 --sft-w 0.2 --ul-w 0.5 --lr 2e-5 --emb-lr 2e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$nd.log 2>&1
ckd=$(ls -t $S/runs/$nd/step_*.pt 2>/dev/null | head -1); [ -n "$ckd" ] || { say "DPO v3 FAIL: $(tail -3 $S/logs/$nd.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$nd trained: $(grep '"step"' $S/logs/$nd.log | tail -1 | cut -c1-200)"
EVAL $nd $ckd
say DPO3_DONE
