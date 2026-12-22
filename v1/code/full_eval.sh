#!/bin/bash
# full_eval.sh MODEL_DIR NAME (H100): the official HF evaluation of a candidate (chat_eval + full eval_suite), same as the released reference.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=$1; N=$2; [ -s evals/chat_$N.json ] || $PY code/chat_eval.py $M evals/chat_$N.json > evals/chat_$N.log 2>&1
EVAL_LIGHT=0 bash code/eval_suite.sh $M $N
echo "$(date -u +%FT%TZ) [full_eval] $N done: $($PY code/summarize_evals.py $N 2>/dev/null | tail -1 | cut -c1-200)" >> pipeline.log
