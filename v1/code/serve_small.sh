#!/bin/bash
# serve_small.sh start MODEL_DIR PORT KV_GB [SEQS] | stop PORT (H100, 2026-12-20): vLLM server (Epode port, /opt/epode_vllm) for a small
# Epode release model (Note / Verse / Canto) so on-policy sampling runs with continuous batching instead of static HF batches.
# The KV cache size is given in GB (no memory profiling: other jobs on the same GPU change its free memory during start-up).
set -u; export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/opt/cache/vllm
V=/opt/vllm-venv/bin; L=/opt/posttrain_v1/logs/serve_small.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
if [ "$1" = stop ]; then p=$(cat /opt/posttrain_v1/logs/serve_$2.pid 2>/dev/null); c=$(ps -o args= -p "$p" 2>/dev/null)
  case "$c" in *vllm*serve*) kill $p; for i in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 2; done; say "stopped $p (port $2)";; esac; rm -f /opt/posttrain_v1/logs/serve_$2.pid; exit 0; fi
M=$2; PORT=$3; U=$4; SEQS=${5:-512}
nohup setsid $V/vllm serve $M --served-model-name m --host 127.0.0.1 --port $PORT --trust-remote-code --dtype bfloat16 --max-model-len 4096 \
  --max-num-seqs $SEQS --max-num-batched-tokens 16384 --enable-prefix-caching --kv-cache-memory-bytes ${U}G --gpu-memory-utilization ${UTIL:-0.2} --seed 0 --disable-log-requests \
  >> /opt/posttrain_v1/logs/serve_small_$PORT.out 2>&1 < /dev/null &
echo $! > /opt/posttrain_v1/logs/serve_$PORT.pid; say "server $! starting on $M (port $PORT, util $U)"
for i in $(seq 1 120); do curl -s -m 5 http://127.0.0.1:$PORT/health > /dev/null && { say "ready after $((i * 5)) s"; exit 0; }; kill -0 $! 2>/dev/null || { say "server died"; exit 1; }; sleep 5; done
say "not ready after 600 s"; exit 1
