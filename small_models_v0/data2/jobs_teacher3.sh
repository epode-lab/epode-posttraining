set -e
# resume 30B tagging (gen.py skips finished ids) with a smaller memory footprint; then round-2 distillation with Qwen3-1.7B
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; D=/opt/epode_data2
python3 -c "import sys; L=open(sys.argv[1]).read().splitlines(); import json
good=[]
for l in L:
    try: json.loads(l); good.append(l)
    except Exception: pass
open(sys.argv[1],\"w\").write(\"\n\".join(good)+\"\n\")" $D/tag.out.jsonl
env VLLM_MAX_SEQS=1024 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 --gpu-util 0.30 --requests $D/tag.req.jsonl --outs $D/tag.out.jsonl
until [ -f $D/distill1.req.jsonl ]; do sleep 30; done
cd $C && $PYO tag.py parse && $PYO distill.py build --scale 0.45 --prefix distill2
env VLLM_MAX_SEQS=1024 /opt/vllm-venv/bin/python /opt/epode_ev2/code/ev2/gen.py --engine vllm --model /opt/epode_ref_models/Qwen3-1.7B --gpu-util 0.15 --chat-kwargs "{\"enable_thinking\": false}" --requests $D/distill2.req.jsonl --outs $D/distill2.out.jsonl
$PYO distill.py assemble --prefix distill2
