#!/bin/bash
# rl_round8.sh (H200, 2026-12-16 06:45 UTC). Round 7, run H (single checkpoint 33500, 100 steps of 256 rows, one row in 16 an RL
# row, LR 4e-4): GSM8K 50.49 -> 58.38, MBPP 39.2 -> 43.6, MMLU macro 49.67 -> 50.20, 19-metric mean 60.72 -> 61.10; HumanEval
# 37.20 -> 32.93, BoolQ 73.98 -> 69.02. Round 8 answers two questions.
# (1) Is H mergeable into the best model? mixH20 / mixH35 = (1 - a) * ramp_steep + a * rlH export, a = 0.20 / 0.35 (7 min eval each).
# (2) What part of H's changes comes from the RL rows? Hc: the same run without RL rows (format rows every 250 as in normal training).
# Waits for round 7 (pid given as $1) to finish. Log rl/round8.log. Deletes nothing.
set -u; K=/opt/h200_run; L=$K/rl/round8.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python
gpu_free(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_gpu(){ until gpu_free; do sleep 10; done; sleep 5; until gpu_free; do sleep 10; done; }
passk(){ name=$1; f=$2; wait_gpu; ( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh HF_ALLOW_CODE_EVAL=1 CUDA_VISIBLE_DEVICES=0 PK_K=8 PK_ROWS=512
    $PY /opt/uh_results_live/opt_uh/bench/passk.py $f /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $K/evals/$name/passk8.json > $K/evals/$name/passk8.log 2>&1 )
  say "passk8 $name: $(grep -h '^PASSK ' $K/evals/$name/passk8.log | cut -c1-330 | tr '\n' ' ')"; }
while kill -0 "$1" 2>/dev/null; do sleep 15; done; say "round 8 starts"
for a in 20 35; do
  taskset -c 8-23 /opt/te-venv/bin/python $K/rl/mix_export.py $K/merges/ramp_steep.pt $K/evals/rlH/model.pt 0.$a $K/merges/mixH$a.pt >> $L 2>&1 || { say "mixH$a build failed"; continue; }
  wait_gpu; W=3 bash $K/eval_h200.sh mixH$a $K/merges/mixH$a.pt; say "eval mixH$a: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"
done
$PY $K/cmp_evals.py ramp_steep_33500 mixH20 mixH35 rlH >> $L 2>&1
wait_gpu
SRC_CK=$K/ckpt/step_0033500.pt MODE=rl RL_TAG=Hc RL_ROWS=/opt/fd1t/fmt_v4_1/rows.u16 RL_EVERY=250 RL_STEPS=100 RL_ACCUM=64 RL_LR=4e-4 bash $K/run_rl.sh > $K/rl/runHc.out 2>&1
say "run Hc (control of H: no RL rows) rc=$? $(grep -a step_audit $K/r33500_rl_h200_Hc/log.jsonl | tail -1 | cut -c40-150)"
wait_gpu; ck=$K/r33500_rl_h200_Hc/step_0033600.pt
if [ -s $ck ]; then W=3 bash $K/eval_h200.sh rlHc $ck; say "eval rlHc: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; $PY $K/cmp_evals.py single33500 rlHc rlH >> $L 2>&1; passk rlHc $K/evals/rlHc/model.pt
else say "run Hc left no checkpoint: $(tail -2 $K/rl/runHc.out | cut -c1-300)"; fi
say ROUND8_DONE
