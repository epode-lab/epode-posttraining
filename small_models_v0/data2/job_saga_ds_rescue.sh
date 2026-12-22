# Saga IF-RL: re-rescue the all-fail prompts of the given rounds with DeepSeek (best-of-4, T 0.7) instead of the local
# Qwen3-30B (60-prompt test: 56.7% vs 16.7% pass), then re-assemble each round's pairs. usage: job_saga_ds_rescue.sh "ROUNDS"
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; D=/opt/epode_data2
for R in $1; do
  DS_THREADS=48 python3 $C/deepseek_teacher.py gen $D/pairs_$R.teacher_in.jsonl $D/pairs_$R.teacher_ds.jsonl 0 4
  $PYO $C/deepseek_teacher.py score $R $D/pairs_$R.teacher_ds.jsonl $D/pairs_$R.teacher_out.jsonl
  $PYO $C/deepseek_teacher.py merge $R $D/pairs_$R.teacher_ds.jsonl
  (cd $C && $PYO ifrl.py assemble $R)
done
touch $D/ds_rescue_saga.done
echo DS_RESCUE_DONE
