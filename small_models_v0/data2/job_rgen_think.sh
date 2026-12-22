set -e
D=/opt/epode_data2; C=/opt/epode_data2/code/data2; PYO=/opt/omni-tide-20261102/.venv/bin/python
env VLLM_MAX_SEQS=1024 GEN_STREAM=1 VLLM_KV_DTYPE=fp8 VLLM_KV_GB=${THINK_KV_GB:-40} VLLM_LOG_STATS=1 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/epode_ref_models/Qwen3-30B-A3B-Thinking-2507-FP8 --gpu-util ${THINK_UTIL:-0.33} --requests $D/rgen_think.req.jsonl --outs $D/rgen_think.out.jsonl
cd $C && $PYO rgen.py assemble think
