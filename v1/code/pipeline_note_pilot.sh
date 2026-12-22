#!/bin/bash
# pipeline_note_pilot.sh (Pro): runs 001 -> 002 -> evaluations of the Note pilot, one GPU job at a time.
# Each GPU step waits until the continuation evaluations leave the GPU free. Log: /opt/posttrain_v1/pipeline.log
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
gpu_wait(){ until [ ! -e /opt/think/GPU_BUSY ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 5000 ]; do sleep 60; done; }
have(){ f=$1/model.safetensors; sha=$2
  until [ -f $f ] && [ "$(stat -c %s $f)" = 985380692 ] && [ "$(sha256sum $f | cut -d' ' -f1)" = $sha ]; do sleep 120; done; }
B=weights/Note-0.5B-Base; I=weights/Note-0.5B-Instruct
say "waiting for $B"; have $B 49fd9d5c3701665140381aab536593b5defa8f14292c8c176599b87038e5d941; say "base weights verified"
gpu_wait; say "001 overfit check (real weights)"
$PY code/overfit_check.py $B data/raw/magpie.jsonl runs/001_note_overfit > runs/001_note_overfit.log 2>&1
grep -E "PASS|FAIL" runs/001_note_overfit.log >> $L
if grep -q FAIL runs/001_note_overfit.log || ! grep -q 5_resume runs/001_note_overfit.log; then say "001 failed, stopping"; exit 1; fi
rm -rf runs/001_note_overfit/reload_test
gpu_wait; say "002 SFT 2M pilot"
$PY code/sft_train.py configs/note_sft_002_pilot2m.json > runs/002_note_sft_pilot2m.log 2>&1 || { say "002 failed"; exit 1; }
say "002 done: $(grep '"event": "eval"' runs/002_note_sft_pilot2m/log.jsonl | tail -1 | cut -c1-200)"
bash code/eval_note.sh /opt/posttrain_v1/$B note_base all; say "eval note_base done"
bash code/eval_note.sh /opt/posttrain_v1/runs/002_note_sft_pilot2m/final note_002 all; say "eval note_002 done"
have $I cdbf82a59c89cc8e606f08eab11af9a78b7861802c1c7aa21b6ef6e55002d773; say "instruct weights verified"
bash code/eval_note.sh /opt/posttrain_v1/$I note_instruct_released all; say "eval note_instruct_released done"
say "PIPELINE_DONE"
