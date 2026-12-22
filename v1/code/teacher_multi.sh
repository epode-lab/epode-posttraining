#!/bin/bash
# teacher_multi.sh N UTIL_EACH SEQS_EACH: N teacher servers on one GPU (ports 8000..), because one vLLM engine is CPU-bound
# (single Python thread at 100 %) long before the B300 is. Stops any running teacher server and teacher_gen first.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
N=${1:-4}; UTIL=${2:-0.22}; SEQS=${3:-512}; BASE=${BASE:-8100}   # port 8001 is taken by the image's nginx
TEACHER=${TEACHER:-/opt/posttrain_v1/teacher/qwen36_35b_a3b_fp8}
if [ "${RESTART:-0}" != 1 ] && curl -s localhost:$BASE/v1/models | grep -q teacher; then      # a teacher is already serving: reuse it
  echo "http://127.0.0.1:$BASE/v1" > logs/teacher_urls; say "teacher: reusing the server on port $BASE"; exit 0
fi
if [ "${RESTART:-0}" = 1 ]; then
  for p in $(pgrep -f "code/teacher_gen.py"); do c=$(tr '\0' ' ' < /proc/$p/cmdline); case "$c" in *python*code/teacher_gen.py*) kill $p;; esac; done
fi
for p in $(pgrep -f "vllm serve /opt/posttrain_v1/teacher"); do kill $p 2>/dev/null; done
while pgrep -f "vllm serve /opt/posttrain_v1/teacher" > /dev/null; do sleep 2; done; sleep 5
if [ "${MPS:-1}" = 1 ] && ! pgrep -f nvidia-cuda-mps-control > /dev/null; then   # MPS: the instances share the GPU concurrently instead of time-slicing
  export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
  nvidia-cuda-mps-control -d && say "MPS daemon started" || say "MPS daemon failed to start"
fi
[ "${MPS:-1}" = 1 ] && export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log
for i in $(seq 0 $((N - 1))); do
  PATH=/opt/vllm-venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda setsid nohup /opt/vllm-venv/bin/vllm serve $TEACHER \
    --served-model-name teacher --port $((BASE + i)) --max-model-len 8192 --max-num-seqs $SEQS --gpu-memory-utilization $UTIL \
    --enable-prefix-caching --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 0, "video": 0}' --seed $i \
    > logs/teacher_serve_$i.log 2>&1 < /dev/null &
  until curl -s localhost:$((BASE + i))/v1/models | grep -q teacher; do sleep 3; kill -0 $! 2>/dev/null || { say "teacher instance $i died"; break; }; done; say "teacher instance $i ready"
done
echo $(for i in $(seq 0 $((N - 1))); do printf "http://127.0.0.1:%d/v1," $((BASE + i)); done | sed 's/,$//') > logs/teacher_urls
say "teacher: $N instances ready (util $UTIL each, $SEQS seqs each)"
