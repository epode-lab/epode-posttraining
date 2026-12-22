#!/bin/bash
# On the 2x A100 secure pod (NVLink between the GPUs): everything lives on the local container disk /root/work. Serves the chat model
# (step-37,750 base + s030 delta, already converted) as one vLLM replica per GPU (data parallel: GPU0 port 8399, GPU1 port 8400),
# OpenAI-compatible, chat template with tool calling, Hermes tool parser.  usage: a100s_serve.sh [MODEL_DIR] [NAME]
W=/root/work; L=$W/serve.log; M=${1:-$W/pt/vllm_models/s030}; N=${2:-odyssey-s030}; say() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
until grep -q PULL_DONE $W/pull.log 2>/dev/null; do sleep 10; done
for d in omni-tide-20261102 vllm-venv posttrain_v1 flag_eval fd1t epode_vllm think pt posttrain_b300_backup; do [ -e /opt/$d ] || ln -s $W/$d /opt/$d; done
mkdir -p $W/hf_home $W/cache $W/tmp; [ -e /opt/hf_home ] || ln -s $W/hf_home /opt/hf_home; [ -e /opt/cache ] || ln -s $W/cache /opt/cache; [ -e /opt/tmp ] || ln -s $W/tmp /opt/tmp
export HF_HOME=$W/hf_home XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp TRITON_CACHE_DIR=$W/cache/triton VLLM_CACHE_ROOT=$W/cache/vllm HF_HUB_OFFLINE=1 PYTHONPATH=/opt/epode_vllm/pkg
cp $W/pt/compat/chat_template.jinja $M/chat_template.jinja
for g in 0 1; do
  port=$((8399 + g)); p=$(cat $W/serve_gpu$g.pid 2>/dev/null); c=$(ps -o args= -p "$p" 2>/dev/null); case "$c" in *vllm*serve*) kill $p; sleep 5;; esac
  CUDA_VISIBLE_DEVICES=$g nohup setsid /opt/vllm-venv/bin/vllm serve $M --served-model-name $N --host 0.0.0.0 --port $port --trust-remote-code --dtype bfloat16 \
    --max-model-len 4096 --max-num-seqs 1024 --max-num-batched-tokens 16384 --enable-prefix-caching --gpu-memory-utilization 0.92 --seed 0 \
    --chat-template $M/chat_template.jinja --enable-auto-tool-choice --tool-call-parser hermes --generation-config vllm \
    > $W/serve_gpu$g.log 2>&1 < /dev/null &
  echo $! > $W/serve_gpu$g.pid; say "vLLM replica of $N on GPU$g, port $port, pid $!"
done
for i in $(seq 1 180); do
  ok=0; for port in 8399 8400; do curl -s -m 5 http://127.0.0.1:$port/health > /dev/null && ok=$((ok + 1)); done
  [ $ok = 2 ] && { say "SERVE_READY both replicas after $((i * 5)) s"; exit 0; }
  for g in 0 1; do kill -0 $(cat $W/serve_gpu$g.pid) 2>/dev/null || { say "replica $g died"; grep -m3 -i "error" $W/serve_gpu$g.log >> $L; exit 1; }; done; sleep 5
done; say "replicas not ready after 900 s"
