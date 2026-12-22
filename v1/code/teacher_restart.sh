#!/bin/bash
# teacher_restart.sh UTIL SEQS: restart the teacher server with a new memory share and resume both teacher_gen runs (they skip done ids).
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
UTIL=${1:-0.90}; SEQS=${2:-1024}
for p in $(pgrep -f "code/teacher_gen.py"); do c=$(tr '\0' ' ' < /proc/$p/cmdline); case "$c" in *python*code/teacher_gen.py*) kill $p;; esac; done
for p in $(pgrep -f "code/stage1_teacher.sh|code/stage1_zh.sh"); do c=$(tr '\0' ' ' < /proc/$p/cmdline); case "$c" in "bash code/stage1_"*) kill $p;; esac; done
p=$(pgrep -f "vllm serve /opt/posttrain_v1/teacher" | head -1); [ -n "$p" ] && kill $p; while pgrep -f "vllm serve /opt/posttrain_v1/teacher" > /dev/null; do sleep 2; done; sleep 5
PATH=/opt/vllm-venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda setsid nohup /opt/vllm-venv/bin/vllm serve ${TEACHER:-/opt/posttrain_v1/teacher/qwen38_27b_fp8} \
  --served-model-name teacher --port 8000 --max-model-len 8192 --max-num-seqs $SEQS --gpu-memory-utilization $UTIL --enable-prefix-caching \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 0, "video": 0}' --seed 0 > logs/teacher_serve.log 2>&1 < /dev/null &
until curl -s localhost:8000/v1/models > /dev/null; do sleep 5; done; say "teacher server restarted (util $UTIL, seqs $SEQS)"
( /opt/vllm-venv/bin/python code/teacher_gen.py data/teacher_v1/tasks.jsonl data/teacher_v1/teacher_out.jsonl --conc 768 >> logs/teacher_gen.log 2>&1
  say "en teacher generation finished: $(tail -1 logs/teacher_gen.log)" ) &
( /opt/vllm-venv/bin/python code/teacher_gen.py data/teacher_v1_zh/tasks.jsonl data/teacher_v1_zh/teacher_out.jsonl --conc 256 >> logs/teacher_gen_zh.log 2>&1
  say "zh teacher generation finished: $(tail -1 logs/teacher_gen_zh.log)" ) &
wait
