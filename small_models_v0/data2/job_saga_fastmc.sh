# Old Saga harness (fast_mc = fulleval7b numbers) for avg8 + MMLU of one Saga stage: job_saga_fastmc.sh NAME CKPT.pt
set -e
mkdir -p /opt/epode_ev2/results/$1
cd /opt/keyframe-v12-20261106
PYTHONPATH=/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME=/opt/hf17 FASTMC_ENGINE=/opt/t18ev/fused \
  /opt/omni-tide-20261102/.venv/bin/python fast_mc.py --ckpt $2 --out /opt/epode_ev2/results/$1/fastmc.json \
  --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,mmlu --fewshot mmlu:5
