# Judge-selected quality preference round for Canto, on top of Canto APO round 1 (reuses the Qwen3-1.7B / 4B candidates and scores).
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
Q=/opt/epode_data2/qp; RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py
INIT=${QP_CANTO_INIT:-apo_canto_s3_canto_lr1e-5}; POL=/opt/epode_runs/$INIT/hf
until [ -f $POL/model.safetensors ] && [ -s $Q/qp.judge.out.jsonl ]; do sleep 60; done
[ -f $Q/qp.canto.out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind canto3b --model $POL --runtime $RT --batch 128 \
    --requests $Q/qp.req.jsonl --outs $Q/qp.canto.out.jsonl && touch $Q/qp.canto.out.jsonl.done; }
if [ ! -s $Q/qp.judge_canto.out.jsonl ]; then
  QP_TAG=_canto $PYO $C/qpref.py judge canto
  GEN_STREAM=1 VLLM_MAX_SEQS=512 VLLM_KV_GB=40 $VP $E/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 --gpu-util 0.30 \
      --requests $Q/qp.judge_canto.req.jsonl --outs $Q/qp.judge_canto.out.jsonl.part && mv $Q/qp.judge_canto.out.jsonl.part $Q/qp.judge_canto.out.jsonl
fi
$PYO $C/qpref.py assemble canto
R=/opt/epode_runs/qp_canto
INITW=$(python3 -c "import json; print(json.load(open('/opt/epode_runs/$INIT/LATEST.json'))['path'])" 2>/dev/null || echo /opt/epode_runs/$INIT/final.pt)
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind canto3b --init $INITW --orig-hf /opt/epode_runs/init/canto_base_hf \
    --pairs /opt/epode_data2/pairs_qp_canto.jsonl --out $R --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
$PYO $E/run_eval.py --name qp_canto --engine epode --kind canto3b --model $R/hf --batch 96 --tasks chat_open,mtc,ifeval,multiif,gsm8k,humanevalplus,mbppplus
$PYO $E/p0suite.py gen qp_canto epode $R/hf canto3b --batch 96
echo QP_CANTO_DONE
