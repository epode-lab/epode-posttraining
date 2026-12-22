#!/bin/bash
# fe.sh MODEL_DIR NAME PORT [KV_GB] (H100): start a vLLM server on MODEL_DIR, run fast_eval.py, stop the server.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
M=$1; N=$2; PORT=$3; KV=${4:-8}
for t in 1 2 3 4 5; do UTIL=${UTIL:-0.2} bash code/serve_small.sh start $M $PORT $KV 512 && break; sleep 90; done
VGEN_URL=http://127.0.0.1:$PORT/v1/completions $PY code/fast_eval.py $M $N > logs/fe_$N.log 2>&1
bash code/serve_small.sh stop $PORT
echo "$(date -u +%FT%TZ) [fast_eval] $N: $(tail -1 logs/fe_$N.log | cut -c1-200)" >> pipeline.log
