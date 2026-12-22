#!/bin/bash
# serve.sh start MODEL_DIR [GPU_FRACTION] | stop : the Odyssey vLLM port (/opt/epode_vllm, vLLM 0.35) on 127.0.0.1:8399 for sampling.
# GPU_FRACTION (default 0.62) leaves room for the idle experiment runner (28 GB) on the 94 GB card. Log /data/pt/logs/serve.log.
set -u; L=/data/pt/logs/serve.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/opt/cache/vllm PYTHONPATH=/opt/epode_vllm/pkg
V=/opt/vllm-venv/bin; PIDF=/data/pt/serve.pid
if [ "$1" = stop ]; then
  p=$(cat $PIDF 2>/dev/null); c=$(ps -o args= -p "$p" 2>/dev/null)
  case "$c" in *vllm*serve*) kill $p; for i in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 2; done; say "stopped server $p";; *) say "stop: no server";; esac
  rm -f $PIDF; exit 0
fi
D=$2; U=${3:-0.62}; [ -f $D/CONVERTED ] || { say "not a converted model: $D"; exit 1; }
nohup setsid $V/vllm serve $D --served-model-name odyssey --host 127.0.0.1 --port 8399 --trust-remote-code --dtype bfloat16 \
  --max-model-len 4096 --max-num-seqs ${EV_SEQS:-1024} --max-num-batched-tokens ${EV_BATCH_TOK:-16384} --enable-prefix-caching \
  --gpu-memory-utilization $U --seed 0 --disable-log-requests >> /data/pt/logs/serve_out.log 2>&1 < /dev/null &
echo $! > $PIDF; say "server $! starting on $D (gpu fraction $U)"
for i in $(seq 1 180); do curl -s -m 5 http://127.0.0.1:8399/health > /dev/null && { say "server ready after $((i * 5)) s"; exit 0; }; kill -0 $(cat $PIDF) 2>/dev/null || { say "server died"; tail -n 5 /data/pt/logs/serve_out.log >> $L; exit 1; }; sleep 5; done
say "server not ready after 900 s"; exit 1
