set -e
D=/opt/epode_data2; C=/opt/epode_data2/code/data2; PYO=/opt/omni-tide-20261102/.venv/bin/python
env VLLM_MAX_SEQS=768 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 --gpu-util 0.32 --requests $D/kngen.req.jsonl $D/ifgen.req.jsonl --outs $D/kngen.out.jsonl $D/ifgen.out.jsonl
cd $C && $PYO kngen.py assemble && $PYO ifgen.py assemble
