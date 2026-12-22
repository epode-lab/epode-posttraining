set -e
# tagging (data selection) with the 30B instruct model; Stage-2 distillation answers with Qwen3-1.7B (non-thinking)
G30="env VLLM_MAX_SEQS=1024 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 --gpu-util 0.55"
G17="env VLLM_MAX_SEQS=1024 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/epode_ref_models/Qwen3-1.7B --gpu-util 0.40"
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; D=/opt/epode_data2
$G30 --requests $D/tag.req.jsonl --outs $D/tag.out.jsonl
cd $C && $PYO tag.py parse && $PYO distill.py build
$G17 --chat-kwargs "{\"enable_thinking\": false}" --requests $D/distill.req.jsonl --outs $D/distill.out.jsonl
$PYO distill.py assemble
