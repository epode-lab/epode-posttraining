#!/bin/bash
# stage2_sft.sh (B300): after the teacher runs end -> teacher data to raw -> 50M mix -> 4 SFT ablations in parallel -> full evals -> judge.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
while pgrep -f "code/teacher_gen.py" > /dev/null; do sleep 60; done; say "stage2: teacher runs ended"
p=$(pgrep -f "vllm serve /opt/posttrain_v1/teacher" | head -1); [ -n "$p" ] && kill $p; while pgrep -f "vllm serve /opt/posttrain_v1/teacher" > /dev/null; do sleep 2; done
cat data/teacher_v1/teacher_out.jsonl data/teacher_v1_zh/teacher_out.jsonl > data/teacher_v1/teacher_out_all.jsonl
$PY code/teacher_to_raw.py data/teacher_v1/teacher_out_all.jsonl data/teacher_v1/raw data/raw > logs/teacher_to_raw.log 2>&1; say "teacher_to_raw: $(tail -c 600 logs/teacher_to_raw.log)"
$PY code/build_mix.py configs/mix_note_v1_50m.json > logs/mix_50m.log 2>&1; say "mix 50M: $(tail -1 logs/mix_50m.log)"
grep -v '"src": "magicoder"' data/mix_note_v1_50m/train.jsonl > data/mix_note_v1_50m/train_no_magicoder.jsonl
for c in A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode; do $PY code/sft_train.py configs/note_sft_010_$c.json > runs/010_$c.log 2>&1 & sleep 20; done; wait
say "stage2: 4 SFT runs ended: $(for c in A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode; do grep '"event": "eval"' runs/010_sft50m_$c/log.jsonl | tail -1 | grep -o '"step": [0-9]*, "dev_loss": [0-9.]*'; done | tr '\n' ' ')"
M="weights/Note-0.5B-Base:note_base weights/Note-0.5B-Instruct:note_instruct_released"
for c in A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode; do M="$M runs/010_sft50m_$c/final:sft50m_$c"; done
for m in $M; do d=${m%%:*}; n=${m##*:}
  ( $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n ) &
  sleep 10; done; wait; say "stage2: evals done"
TEACHER=/opt/posttrain_v1/teacher/qwen36_35b_a3b_fp8; PATH=/opt/vllm-venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda setsid nohup /opt/vllm-venv/bin/vllm serve $TEACHER \
  --served-model-name teacher --port 8000 --max-model-len 8192 --max-num-seqs 512 --gpu-memory-utilization 0.6 --enable-prefix-caching \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 0, "video": 0}' --seed 0 > logs/teacher_serve_judge.log 2>&1 < /dev/null &
until curl -s localhost:8000/v1/models > /dev/null; do sleep 5; done
for c in A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode; do
  /opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_sft50m_$c.samples.jsonl evals/chat_note_instruct_released.samples.jsonl evals/judge_sft50m_${c}_vs_released.json > /dev/null 2>&1; done
$PY code/summarize_evals.py note_base note_instruct_released sft50m_A_lr3e5 sft50m_B_lr5e5 sft50m_C_lr2e5 sft50m_D_lr3e5_nocode > evals/TABLE_stage2.md 2>&1
for c in A_lr3e5 B_lr5e5 C_lr2e5 D_lr3e5_nocode; do echo "judge $c vs released: $(cat evals/judge_sft50m_${c}_vs_released.json | tr -d '\n' | cut -c1-200)" >> evals/TABLE_stage2.md; done
say "STAGE2_DONE"
