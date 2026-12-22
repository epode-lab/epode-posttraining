set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; D=/opt/epode_data2
until [ $(wc -l < $D/tag.out.jsonl) -ge 600000 ]; do sleep 30; done
cd $C && $PYO tag.py parse && $PYO distill.py build --scale 0.6 --prefix distill1
env VLLM_MAX_SEQS=1024 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/epode_ref_models/Qwen3-1.7B --gpu-util 0.15 --chat-kwargs "{\"enable_thinking\": false}" --requests $D/distill1.req.jsonl --outs $D/distill1.out.jsonl
$PYO distill.py assemble --prefix distill1
