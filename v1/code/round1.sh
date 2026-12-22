#!/bin/bash
# round1.sh (B300): finish the teacher data -> mixes for Note and Verse -> 4 Note + 2 Verse SFT runs in parallel -> full evals
# (base, released Instruct, every new model) -> pairwise judge against the released Instruct -> evals/TABLE_round1.md
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
while pgrep -f "code/teacher_gen.py" > /dev/null; do sleep 30; done
for pass in 1 2; do      # rows that errored (a server restart, a dead port) are simply not in the output: run them again
  /opt/vllm-venv/bin/python code/teacher_gen.py data/teacher_v1/tasks_v2.jsonl data/teacher_v1/teacher_out.jsonl --url $(cat logs/teacher_urls) --conc 1900 >> logs/teacher_gen.log 2>&1
done; say "round1: teacher data complete: $(wc -l < data/teacher_v1/teacher_out.jsonl) en + $(wc -l < data/teacher_v1_zh/teacher_out.jsonl) zh rows"
for p in $(pgrep -f "vllm serve /opt/posttrain_v1/teacher"); do kill $p 2>/dev/null; done; while pgrep -f "vllm serve /opt/posttrain_v1/teacher" > /dev/null; do sleep 2; done
cat data/teacher_v1/teacher_out.jsonl data/teacher_v1_zh/teacher_out.jsonl > data/teacher_v1/teacher_out_all.jsonl
$PY code/teacher_to_raw.py data/teacher_v1/teacher_out_all.jsonl data/teacher_v1/raw data/raw > logs/teacher_to_raw.log 2>&1; say "teacher_to_raw: $(tail -c 700 logs/teacher_to_raw.log)"
$PY code/build_mix.py configs/mix_note_v1_50m.json > logs/mix_note.log 2>&1 &
$PY code/build_mix.py configs/mix_verse_v1.json > logs/mix_verse.log 2>&1 & wait
say "mix note: $(tail -1 logs/mix_note.log) | mix verse: $(tail -1 logs/mix_verse.log)"
grep -v '"src": "magicoder"' data/mix_note_v1_50m/train.jsonl > data/mix_note_v1_50m/train_no_magicoder.jsonl
NOTE="A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode"; VERSE="A_lr2e5 B_lr3e5"
for c in $NOTE; do $PY code/sft_train.py configs/note_sft_010_$c.json > runs/010_$c.log 2>&1 & sleep 15; done
for c in $VERSE; do $PY code/sft_train.py configs/verse_sft_020_$c.json > runs/020_$c.log 2>&1 & sleep 15; done; wait
say "round1: SFT runs ended: $(for d in runs/010_sft50m_* runs/020_verse_sft_*; do echo "$(basename $d) $(grep '"event": "eval"' $d/log.jsonl | tail -1 | grep -o '"step": [0-9]*, "dev_loss": [0-9.]*')"; done | tr '\n' ';')"
ev(){ d=$1; n=$2; $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
ev weights/Note-0.5B-Base note_base & ev weights/Note-0.5B-Instruct note_instruct_released & ev weights/Verse-1B-Base verse_base & ev weights/Verse-1B-Instruct verse_instruct_released & wait
for c in $NOTE; do ev runs/010_sft50m_$c/final note_sft_$c & done; for c in $VERSE; do ev runs/020_verse_sft_$c/final verse_sft_$c & done; wait; say "round1: evals done"
BASE=8100 MPS=0 bash code/teacher_multi.sh 1 0.5 512 > logs/teacher_judge.log 2>&1
for c in $NOTE; do /opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_note_sft_$c.samples.jsonl evals/chat_note_instruct_released.samples.jsonl evals/judge_note_sft_${c}.json --url http://127.0.0.1:8100/v1 > /dev/null 2>&1; done
for c in $VERSE; do /opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_verse_sft_$c.samples.jsonl evals/chat_verse_instruct_released.samples.jsonl evals/judge_verse_sft_${c}.json --url http://127.0.0.1:8100/v1 > /dev/null 2>&1; done
{ $PY code/summarize_evals.py note_base note_instruct_released $(for c in $NOTE; do echo note_sft_$c; done) verse_base verse_instruct_released $(for c in $VERSE; do echo verse_sft_$c; done)
  echo; for f in evals/judge_*.json; do echo "$(basename $f .json) vs released: $(python3 -c "import json;d=json.load(open('$f'));print({k:d[k] for k in ('all','en','zh') if k in d})")"; done; } > evals/TABLE_round1.md 2>&1
say "ROUND1_DONE"
