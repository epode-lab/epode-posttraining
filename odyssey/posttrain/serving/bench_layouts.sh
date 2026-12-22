#!/bin/bash
# Distributed-inference comparison (2x A100 80 GB, NVLink) for Odyssey 15B: one-GPU replicas, tensor parallel, and
# data-parallel attention + expert-parallel MoE (vLLM needs the expert count as an override). Per mode: greedy answers on 64 maths prompts (compared with
# the one-GPU replicas afterwards) and the RL sampling benchmark (512 prompts x 8 answers, temperature 1, up to 512 new tokens).
# A server that dies is reported at once with its first error line. At the end the two one-GPU replicas come back (1,024 sequences each).
W=/root/work; M=$W/pt/vllm_models/s030; B=$W/bench; L=$B/modes.log; PY=/opt/omni-tide-20261102/.venv/bin/python; POOL=$W/pt/pools/math.jsonl
export HF_HOME=$W/hf_home XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp TRITON_CACHE_DIR=$W/cache/triton VLLM_CACHE_ROOT=$W/cache/vllm HF_HUB_OFFLINE=1 PYTHONPATH=/opt/epode_vllm/pkg
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
alive() { for f in "$@"; do c=$(ps -o args= -p "$(cat $f 2>/dev/null)" 2>/dev/null); case "$c" in *vllm*serve*) ;; *) return 1;; esac; done; return 0; }
stop_all() { for f in $W/serve_gpu0.pid $W/serve_gpu1.pid $B/srv.pid; do p=$(cat $f 2>/dev/null); c=$(ps -o args= -p "$p" 2>/dev/null); case "$c" in *vllm*serve*) kill $p;; esac; done
  for i in $(seq 1 60); do alive $W/serve_gpu0.pid || alive $W/serve_gpu1.pid || alive $B/srv.pid || break; sleep 3; done; sleep 15; }
COMMON="--served-model-name odyssey-s030 --trust-remote-code --dtype bfloat16 --max-model-len 4096 --max-num-batched-tokens 16384 --enable-prefix-caching --gpu-memory-utilization 0.92 --seed 0 --generation-config vllm --max-num-seqs 1024"
ready() { local pidf=$1; shift; for i in $(seq 1 240); do ok=1; for port in "$@"; do curl -s -m 5 http://127.0.0.1:$port/health > /dev/null || ok=0; done; [ $ok = 1 ] && return 0
  for f in $pidf; do alive $f || return 1; done; sleep 5; done; return 1; }
run_mode() { local name=$1 urls=$2; $PY $W/greedy_check.py $urls $POOL $B/greedy_$name.json >> $L 2>&1
  $PY $W/bench_serve.py $urls $POOL $B/$name.json --k 8 --n 512 --max-new 512 --temp 1.0 --conc 128,256 > $B/$name.log 2>&1; say "$name done: $(tail -1 $B/$name.log | cut -c1-220)"; }
stop_all; say "START2"
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g nohup setsid /opt/vllm-venv/bin/vllm serve $M $COMMON --port $((8399 + g)) > $B/dp2_gpu$g.log 2>&1 < /dev/null & echo $! > $W/serve_gpu$g.pid; done
if ready "$W/serve_gpu0.pid $W/serve_gpu1.pid" 8399 8400; then $PY $W/greedy_check.py http://127.0.0.1:8399/v1,http://127.0.0.1:8400/v1 $POOL $B/greedy_dp2.json >> $L 2>&1; say "dp2 greedy reference saved"; else say "dp2 FAILED"; fi
stop_all
CUDA_VISIBLE_DEVICES=0,1 nohup setsid /opt/vllm-venv/bin/vllm serve $M $COMMON --port 8399 --tensor-parallel-size 2 > $B/tp2.srv.log 2>&1 < /dev/null & echo $! > $B/srv.pid
if ready $B/srv.pid 8399; then run_mode tp2 http://127.0.0.1:8399/v1; else say "tp2 FAILED: $(grep -m1 -E 'Error:|error:' $B/tp2.srv.log | cut -c1-240)"; fi
stop_all
CUDA_VISIBLE_DEVICES=0,1 nohup setsid /opt/vllm-venv/bin/vllm serve $M $COMMON --port 8399 --data-parallel-size 2 --enable-expert-parallel --hf-overrides '{"num_experts": 80}' > $B/dp2_ep.srv.log 2>&1 < /dev/null & echo $! > $B/srv.pid
if ready $B/srv.pid 8399; then run_mode dp2_ep http://127.0.0.1:8399/v1; else say "dp2_ep FAILED: $(grep -m1 -E 'Error:|error:' $B/dp2_ep.srv.log | cut -c1-240)"; fi
stop_all
bash $W/a100s_serve.sh >> $L 2>&1; say "MODES2_DONE"
