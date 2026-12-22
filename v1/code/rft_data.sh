#!/bin/bash
# rft_data.sh note|verse (B300): math rejection-sampling data, run next to the family pipeline (the in-pipeline RFT sampling was
# killed together with a teacher server under MPS and trained on nothing). The DPO model samples 4 answers for 3,000 math
# prompts; the shortest correct, properly stopped answer per prompt is kept -> data/rft_<family>_text.jsonl, which
# family_extra.sh adds to its supervised step.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; F=$1; say(){ echo "$(date -u +%FT%TZ) [$F rft] $*" >> $L; }
M=runs/2${F}_dpo/final; [ -f $M/model.safetensors ] || { say "no DPO model"; exit 1; }
[ -s data/rft_${F}_rows.jsonl ] || { say "no rows"; exit 1; }
for try in 1 2 3; do $PY code/onpolicy_gen.py $M data/rft_${F}_rows.jsonl data/rft_${F}_samples.jsonl --samples 4 --temperature 0.8 > logs/rft_gen2_$F.log 2>&1 && break; sleep 45; done
$PY code/build_rft.py data/rft_${F}_samples.jsonl data/rft_${F}_text.jsonl > logs/rft_build_$F.log 2>&1
say "RFT_DATA_READY $(tail -1 logs/rft_build_$F.log)"
