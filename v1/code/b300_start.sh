#!/bin/bash
# b300_start.sh: start the teacher server, the Chinese source pull and the Note pilot on the B300 (all in parallel).
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1; mkdir -p logs runs evals data/eval
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
# 1 teacher: Qwen3.8-27B-FP8, thinking off per request, ~55 % of the GPU so training and evaluation run next to it
PATH=/opt/vllm-venv/bin:$PATH setsid nohup /opt/vllm-venv/bin/vllm serve /opt/posttrain_v1/teacher/qwen38_27b_fp8 --served-model-name teacher --port 8000 \
  --max-model-len 8192 --max-num-seqs 512 --gpu-memory-utilization 0.55 --enable-prefix-caching --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' --seed 0 > logs/teacher_serve.log 2>&1 < /dev/null &
echo $! > logs/teacher_serve.pid; say "teacher server starting"
# 2 Chinese source (gated; needs a token with access)
GATED_OK=infinity_zh setsid nohup nice -n 10 $PY code/prep_sources.py /opt/posttrain_v1/data 200000 > logs/prep_zh.log 2>&1 < /dev/null &
# 3 English open prompts for stop / loop / judge (Chinese added once the Chinese pool exists)
$PY code/make_open_prompts.py data/eval/open_prompts.jsonl > logs/open_prompts.log 2>&1
# 4 pilot: 001 overfit check with real weights, then 002 SFT 2M, then chat evals of base / 002 / released instruct
( B=weights/Note-0.5B-Base
  $PY code/overfit_check.py $B data/raw/magpie.jsonl runs/001_note_overfit > runs/001_note_overfit.log 2>&1
  grep -E "PASS|FAIL" runs/001_note_overfit.log >> $L
  if grep -q FAIL runs/001_note_overfit.log || ! grep -q 5_resume runs/001_note_overfit.log; then say "001 failed"; exit 1; fi
  rm -rf runs/001_note_overfit/reload_test
  $PY code/sft_train.py configs/note_sft_002_pilot2m.json > runs/002_note_sft_pilot2m.log 2>&1 || { say "002 failed"; exit 1; }
  say "002 done: $(grep '"event": "eval"' runs/002_note_sft_pilot2m/log.jsonl | tail -1 | cut -c1-160)"
  for m in "$B note_base" "runs/002_note_sft_pilot2m/final note_002" "weights/Note-0.5B-Instruct note_instruct_released"; do set -- $m
    $PY code/chat_eval.py /opt/posttrain_v1/$1 evals/chat_$2.json > evals/chat_$2.log 2>&1 &
  done; wait; say "pilot chat evals done"
) > /dev/null 2>&1 &
