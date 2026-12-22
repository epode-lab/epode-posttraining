#!/bin/bash
# if_stage.sh note|verse (B300): instruction-following pairs for the family's best SFT model, built while the family's other
# rounds run. Teacher answers for the 3,200 constraint prompts (shared by both families) -> the model samples 3 answers per
# prompt -> the IFEval checkers judge every answer -> pairs (chosen = own passing answer, else a passing teacher answer).
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; F=$1; say(){ echo "$(date -u +%FT%TZ) [$F if] $*" >> $L; }
declare -A DIR=([note_sft_A_lr3e5]=runs/010_sft50m_A_lr3e5/final [note_sft_B_lr5e5]=runs/010_sft50m_B_lr5e5/final [note_sft_C_lr2e5]=runs/010_sft50m_C_lr2e5/final [note_sft_D_lr3e5_nocode]=runs/010_sft50m_D_lr3e5_nocode/final [verse_sft_A_lr2e5]=runs/020_verse_sft_A_lr2e5/final [verse_sft_B_lr3e5]=runs/020_verse_sft_B_lr3e5/final)
until grep -q "\[$F\] R1 best SFT:" $L; do sleep 20; done
B=$(grep "\[$F\] R1 best SFT:" $L | tail -1 | sed 's/.*R1 best SFT: \([A-Za-z0-9_]*\).*/\1/'); M=${DIR[$B]}; [ -n "$M" ] || { say "unknown best model $B"; exit 1; }
if [ ! -s data/if_teacher_out.jsonl ] && mkdir data/if_teacher.lock 2>/dev/null; then
  $PY code/if_round.py tasks data/if_prompts.jsonl data/if_teacher_tasks.jsonl
  ( until curl -s localhost:8100/v1/models | grep -q teacher; do sleep 10; done
    /opt/vllm-venv/bin/python code/teacher_gen.py data/if_teacher_tasks.jsonl data/if_teacher_out.jsonl --url http://127.0.0.1:8100/v1 --conc 256 > logs/teacher_gen_if.log 2>&1 ) &
fi
$PY code/if_round.py sample $M data/if_prompts.jsonl data/if_${F}_samples.jsonl 3 > logs/if_sample_$F.log 2>&1; say "samples ($B): $(tail -1 logs/if_sample_$F.log)"
while pgrep -f "teacher_gen.py data/if_teacher_tasks.jsonl" > /dev/null; do sleep 10; done
$PY code/if_round.py pairs data/if_${F}_samples.jsonl data/if_${F}_pairs.jsonl data/if_teacher_out.jsonl > logs/if_pairs_$F.log 2>&1
say "IF_PAIRS_READY $(tail -1 logs/if_pairs_$F.log)"
