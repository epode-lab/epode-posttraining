#!/bin/bash
# if_boost_data.sh (B300): supervised instruction-following data for Note and Verse. 24,000 new constraint prompts (IFEval
# registry constraints on base requests from our own pool, seed 2) -> teacher answers -> kept only when the official checkers
# pass and the answer ended by itself -> data/ifsft_rows.jsonl (+ the 3,200 earlier prompts' verified teacher answers).
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) [if boost] $*" >> $L; }
$PY code/if_round.py build data/mix_verse_v1/rows_train.jsonl data/ifb_prompts.jsonl 24000 2 ifb > logs/ifb_build.log 2>&1; say "prompts: $(tail -1 logs/ifb_build.log)"
$PY code/if_round.py tasks data/ifb_prompts.jsonl data/ifb_teacher_tasks.jsonl
BASE=8100 MPS=1 bash code/teacher_multi.sh 1 0.22 1024 > logs/teacher_ifb_server.log 2>&1
for pass in 1 2; do /opt/vllm-venv/bin/python code/teacher_gen.py data/ifb_teacher_tasks.jsonl data/ifb_teacher_out.jsonl --url http://127.0.0.1:8100/v1 --conc 900 >> logs/teacher_gen_ifb.log 2>&1; done
$PY code/if_round.py verified data/ifb_prompts.jsonl data/ifb_teacher_out.jsonl data/ifsft_rows_b.jsonl > logs/ifb_verified.log 2>&1
$PY code/if_round.py verified data/if_prompts.jsonl data/if_teacher_out.jsonl data/ifsft_rows_a.jsonl >> logs/ifb_verified.log 2>&1
cat data/ifsft_rows_a.jsonl data/ifsft_rows_b.jsonl > data/ifsft_rows.jsonl
say "IFSFT_DATA_READY $(wc -l < data/ifsft_rows.jsonl) verified rows; $(tail -2 logs/ifb_verified.log | tr '\n' ' ' | cut -c1-300)"
