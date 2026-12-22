#!/bin/bash
# eval_note.sh MODEL_DIR NAME [base|chat|all] — Note-size evaluation on Pro, BF16, lm-eval 0.4.13 (shared eval venv).
#   base: avg8 tasks 0-shot (acc / acc_norm) + MMLU 5-shot, likelihood — the regression floor against the README
#   chat: IFEval (prompt/instruction strict) + GSM8K 0-shot CoT, both with the model's chat template, greedy
# Waits until the GPU is free (no continuation evaluation running) before it starts. Results: /opt/posttrain_v1/evals/NAME/
source /opt/posttrain_v1/env.sh
M=$1; N=$2; MODE=${3:-all}; O=/opt/posttrain_v1/evals/$N; mkdir -p $O
until [ ! -e /opt/think/GPU_BUSY ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 5000 ]; do sleep 60; done
LM="$PY -m lm_eval"
MA="pretrained=$M,trust_remote_code=True,dtype=bfloat16"
if [ $MODE = base ] || [ $MODE = all ]; then
  $LM --model hf --model_args $MA,add_bos_token=True --tasks arc_easy,arc_challenge,piqa,winogrande,boolq,openbookqa,sciq,hellaswag \
      --batch_size 32 --seed 1234 --output_path $O/avg8 > $O/avg8.log 2>&1
  $LM --model hf --model_args $MA,add_bos_token=True --tasks mmlu --num_fewshot 5 --batch_size 16 --seed 1234 --output_path $O/mmlu > $O/mmlu.log 2>&1
fi
if [ $MODE = chat ] || [ $MODE = all ]; then
  $LM --model hf --model_args $MA --tasks ifeval --apply_chat_template --batch_size 32 --seed 1234 \
      --gen_kwargs max_gen_toks=1024 --output_path $O/ifeval --log_samples > $O/ifeval.log 2>&1
  $LM --model hf --model_args $MA --tasks gsm8k_cot_zeroshot --apply_chat_template --batch_size 32 --seed 1234 \
      --gen_kwargs max_gen_toks=512 --output_path $O/gsm8k0 --log_samples > $O/gsm8k0.log 2>&1
fi
echo "$(date -u +%FT%TZ) done $N $MODE" >> /opt/posttrain_v1/evals/DONE.log
