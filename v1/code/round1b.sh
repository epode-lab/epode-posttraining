#!/bin/bash
# round1b.sh (B300): round 1 from the SFT runs on (teacher data and both mixes already exist). The 6 runs use token-budget batches
# and run under MPS so that they share the GPU concurrently instead of time-slicing.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
pgrep -f nvidia-cuda-mps-control > /dev/null || { nvidia-cuda-mps-control -d && say "MPS daemon started for training"; }
rm -rf runs/010_sft50m_* runs/020_verse_sft_* runs/010_*.log runs/020_*.log
NOTE="A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode"; VERSE="A_lr2e5 B_lr3e5"
for c in $NOTE; do $PY code/sft_train.py configs/note_sft_010_$c.json > runs/010_$c.log 2>&1 & sleep 15; done
for c in $VERSE; do $PY code/sft_train.py configs/verse_sft_020_$c.json > runs/020_$c.log 2>&1 & sleep 15; done; wait
say "round1: SFT runs ended: $(for d in runs/010_sft50m_* runs/020_verse_sft_*; do echo "$(basename $d) $(grep '"event": "eval"' $d/log.jsonl | tail -1 | grep -o '"step": [0-9]*, "dev_loss": [0-9.]*')"; done | tr '\n' ';')"
ev(){ d=$1; n=$2; $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
ev weights/Note-0.5B-Base note_base & ev weights/Note-0.5B-Instruct note_instruct_released & ev weights/Verse-1B-Base verse_base & ev weights/Verse-1B-Instruct verse_instruct_released & wait
for c in $NOTE; do ev runs/010_sft50m_$c/final note_sft_$c & done; for c in $VERSE; do ev runs/020_verse_sft_$c/final verse_sft_$c & done; wait; say "round1: evals done"
BASE=8100 MPS=1 bash code/teacher_multi.sh 1 0.5 512 > logs/teacher_judge.log 2>&1
for c in $NOTE; do /opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_note_sft_$c.samples.jsonl evals/chat_note_instruct_released.samples.jsonl evals/judge_note_sft_${c}.json --url http://127.0.0.1:8100/v1 > /dev/null 2>&1; done
for c in $VERSE; do /opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_verse_sft_$c.samples.jsonl evals/chat_verse_instruct_released.samples.jsonl evals/judge_verse_sft_${c}.json --url http://127.0.0.1:8100/v1 > /dev/null 2>&1; done
{ $PY code/summarize_evals.py note_base note_instruct_released $(for c in $NOTE; do echo note_sft_$c; done) verse_base verse_instruct_released $(for c in $VERSE; do echo verse_sft_$c; done)
  echo; for f in evals/judge_*.json; do echo "$(basename $f .json) vs released: $(python3 -c "import json;d=json.load(open('$f'));print({k:d[k] for k in ('all','en','zh') if k in d})")"; done; } > evals/TABLE_round1.md 2>&1
say "ROUND1_DONE"
