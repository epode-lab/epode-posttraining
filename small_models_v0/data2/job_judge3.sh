set -e
D=/opt/epode_data2; C=/opt/epode_data2/code/data2; PYO=/opt/omni-tide-20261102/.venv/bin/python
until [ -f $D/distill3_teacher.jsonl ]; do sleep 30; done
cd $C && $PYO judge.py build d3 $D/distill3_teacher.jsonl
env VLLM_MAX_SEQS=1024 GEN_CHUNK=32768 VLLM_LOG_STATS=1 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 --gpu-util 0.27 --requests $D/judge_d3.req.jsonl --outs $D/judge_d3.out.jsonl
$PYO judge.py parse d3
