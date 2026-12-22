#!/bin/bash
# Saga 2B dense distillation (2026-11-28, on pod M; approved).
# Student: build_dense.py init from Chat v5 (24 layers, d 2048, dense SwiGLU 9216 = shared expert + top routed neurons by output
# energy, down-projection refit by ridge least squares to the full MoE output), 1.98B parameters.
# Teachers (frozen, bf16): chat rows of the KD pack -> Chat v5; text rows -> TEXT_T; maths / code SFT pack -> CODE_T
# (picked by validation CE, val_teachers.txt). Loss: logit KL + 0.5 x layer-local FFN reproduction on every block.
# Every 1000 steps a checkpoint; dense_evalwatch.sh scores each one (avg8 / MMLU / MMLU-Pro, GSM8K, HumanEval / HE+).
source /opt/saga_loop/code/env.sh; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=/opt/omni-tide-20261102/.venv/bin/python; O=/opt/saga_chat/runs/dense2b; LG=/opt/saga_loop/logs/dense2b.log
say() { echo "$(date -u +%T) D2B $*" >> $LG; }
INIT=${INIT:-$O/init_chat5_f9216.pt}; STEPS=${STEPS:-4000}; MICRO=${MICRO:-8}; ACCUM=${ACCUM:-8}; SAVE=${SAVE:-500}; OUT=${OUT:-$O/kd}
CHAT_T=/opt/saga_chat/runs/chat5_x24q/step_000111.pt
TEXT_T=${TEXT_T:-$CHAT_T}; CODE_T=${CODE_T:-/dev/shm/runs/coder4_x24q/step_000086.pt}
say "start ($MICRO x $ACCUM, save every $SAVE): init $INIT, steps $STEPS (~$((STEPS * 262144 / 1000000)) M tokens), teachers chat=$(basename $(dirname $CHAT_T)) text=$(basename $(dirname $TEXT_T)) code=$(basename $(dirname $CODE_T))"
cd $RC
$PY $L/code/train_kd2.py --init $INIT --student-cfg kf2b_dense_cfg.json --teacher $CHAT_T --teacher-text $TEXT_T --teacher2 $CODE_T \
  --data /dev/shm/kdpack --data2 /opt/saga_chat/data/pack_coder4 --share-chat 0.25 --share2 0.125 --out $OUT --steps $STEPS \
  --micro $MICRO --accum $ACCUM --lr 1e-4 --emb-lr 2e-5 --warmup 50 --decay-frac 0.25 --beta 0.5 --local-every 4 --teacher-compile \
  --save-every $SAVE --val-every 250 > /opt/saga_chat/logs/dense2b_kd.log 2>&1
say "kd finished: $(grep val_chat /opt/saga_chat/logs/dense2b_kd.log | tail -1 | cut -c1-160)"
say D2B_KD_DONE
