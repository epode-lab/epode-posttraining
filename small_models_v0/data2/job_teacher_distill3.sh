set -e
D=/opt/epode_data2; C=/opt/epode_data2/code/data2; PYO=/opt/omni-tide-20261102/.venv/bin/python
env VLLM_MAX_SEQS=1024 GEN_CHUNK=32768 VLLM_LOG_STATS=1 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 --gpu-util 0.36 --requests $D/distill3.req.jsonl --outs $D/distill3.out.jsonl
cd $C && $PYO distill.py assemble --prefix distill3 --teacher qwen3-30b
