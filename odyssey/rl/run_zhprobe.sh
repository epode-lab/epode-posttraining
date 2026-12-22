#!/bin/bash
# run_zhprobe.sh (H200, 2026-12-16): Chinese punctuation / script probe of the steep-ramp merge 33500 and of the single checkpoint
# export. Takes the GPU only when it is free (round 8 waits the same way); about 3 minutes.
set -u; K=/opt/h200_run; O=$K/evals/zhprobe; mkdir -p $O
gpu_free(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
until gpu_free; do sleep 7; done
source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh CUDA_VISIBLE_DEVICES=0
/opt/omni-tide-20261102/.venv/bin/python $K/rl/zh_punct_probe.py $K/merges/ramp_steep.pt /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $O/ramp_steep.json > $O/ramp_steep.log 2>&1
echo "ZHPROBE rc=$?" >> $O/ramp_steep.log
