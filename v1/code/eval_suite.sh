#!/bin/bash
# eval_suite.sh MODEL_DIR NAME — lm-eval 0.4.13 suite on the B300 (BF16), results in /opt/posttrain_v1/evals/NAME/
#   base protocol (likelihood, BOS prefix): avg8 0-shot, MMLU 5-shot; C-Eval valid + CMMLU 5-shot via zh_mc_eval.py (plain data files)
#   chat protocol (model chat template, greedy): IFEval prompt/instruction strict through lm_tasks/ifeval_local (plain jsonl)
# The GPU is shared with training: a task that runs out of memory waits and is retried with half the batch size (up to 5 tries).
# A piece that already has a result is skipped, so the script can be re-run to fill gaps.
source /opt/posttrain_v1/env.sh; M=$1; N=$2; O=/opt/posttrain_v1/evals/$N; mkdir -p $O
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MA="pretrained=$M,trust_remote_code=True,dtype=bfloat16"; LM="$PY -m lm_eval --model hf --seed 1234"
BIG=$(grep -c '"vocab_size": 100352' $M/config.json)                      # Canto: 100K vocabulary, logits are twice as large
has(){ ls $O/$1/*/results_*.json > /dev/null 2>&1; }
try(){ name=$1; bs=$2; shift 2                                             # try NAME BATCH lm-eval args...
  has $name && return 0
  for t in 1 2 3 4 5; do
    $LM "$@" --batch_size $bs --output_path $O/$name > $O/$name.log 2>&1; has $name && return 0
    grep -q -i -E "out of memory|CUBLAS_STATUS_ALLOC_FAILED|CUDA error|cuDNN error" $O/$name.log || return 1
    sleep $((45 * t)); bs=$(( bs > 2 ? bs / 2 : 2 ))
  done; return 1; }
B8=32; BM=16; BI=32; [ $BIG = 1 ] && { B8=12; BM=6; BI=24; }
try avg8 $B8 --model_args $MA,add_bos_token=True --tasks arc_easy,arc_challenge,piqa,winogrande,boolq,openbookqa,sciq,hellaswag &
grep -q chat_template $M/tokenizer_config.json && try ifeval $BI --model_args $MA --include_path /opt/posttrain_v1/lm_tasks --tasks ifeval_local --apply_chat_template --gen_kwargs max_gen_toks=1024 --log_samples &
if [ "${EVAL_LIGHT:-0}" != 1 ]; then      # EVAL_LIGHT=1 (intermediate candidates): skip the two slow knowledge tests; the final best gets them
  ( [ -s $O/zh_mc.json ] || for t in 1 2 3 4; do $PY /opt/posttrain_v1/code/zh_mc_eval.py $M $O/zh_mc.json > $O/zh.log 2>&1 && break; sleep $((45 * t)); done ) &
  try mmlu $BM --model_args $MA,add_bos_token=True --tasks mmlu --num_fewshot 5 &
fi
wait; echo "$(date -u +%FT%TZ) eval_suite done $N: $(ls $O | grep -v log | tr '\n' ' ')" >> /opt/posttrain_v1/pipeline.log
