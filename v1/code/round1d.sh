#!/bin/bash
# round1d.sh (B300): replaces round1c.sh from the Note evaluations on. round1c used a bare `wait`, which also waited for the
# Verse training running in the background, so the Note evaluations would only have started after Verse finished.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NOTE="A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode"; VERSE="A_lr2e5 B_lr3e5"
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
P=""; for c in $NOTE; do ev runs/010_sft50m_$c/final note_sft_$c & P="$P $!"; sleep 5; done; wait $P
$PY code/summarize_evals.py note_base note_instruct_released $(for c in $NOTE; do echo note_sft_$c; done) > evals/TABLE_round1_note.md 2>&1; say "round1: Note evals done"
while pgrep -f "code/sft_train.py configs/verse_sft_020" > /dev/null; do sleep 20; done
P=""; ev weights/Verse-1B-Base verse_base & P="$P $!"; ev weights/Verse-1B-Instruct verse_instruct_released & P="$P $!"
for c in $VERSE; do ev runs/020_verse_sft_$c/final verse_sft_$c & P="$P $!"; done; wait $P; say "round1: Verse evals done"
$PY code/summarize_evals.py verse_base verse_instruct_released $(for c in $VERSE; do echo verse_sft_$c; done) > evals/TABLE_round1_verse.md 2>&1
say "ROUND1_DONE"
