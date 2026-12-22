#!/bin/bash
# rl_round1.sh (H200, 2026-12-16): runs by itself when the anneal branch ends, so the GPU is never idle between checks.
# 1) wait for the anneal trainer to exit (step_0033600.pt);  2) evaluate the start model for RL (ramp_std_33500 if it was pulled from
# uh, else ramp21000_to_32500) and the annealed checkpoint 33600 (core units, eval_h200.sh);  3) build the RL rows from everything
# uh sampled (rl_build_rows.py);  4) put the merged weights into the 33500 trainer checkpoint (make_rl_start.py);
# 5) RL run A: 50 small steps (32 rows each, every second row an RL row), LR 4e-5 -> 4e-6;  6) evaluate it and print the per-metric
# comparison with the start model (cmp_evals.py). Later rounds are decided from that table. Log /opt/h200_run/rl/round1.log
set -u; K=/opt/h200_run; L=$K/rl/round1.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python
gpu_free(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
until [ -s $K/r33500_anneal_h200/step_0033600.pt ] && gpu_free; do sleep 20; pgrep -f "kl_entry.py --out $K/r33500_anneal_h200" > /dev/null || { gpu_free && break; }; done
say "anneal ended: $(ls $K/r33500_anneal_h200/ | grep step_ | tr '\n' ' ')"
# 22:05 UTC: the merge study on uh ranks ramp_steep (newest five 3,5,7,9,11) first: avg8 69.63, MMLU 50.16, GSM8K 54.74, MBPP 45.2
# (standard ramp 69.31 / 50.00 / 54.28 / 42.6; uniform 69.00) -> it is the RL start model.
START=$K/merges/ramp_steep.pt; SN=ramp_steep_33500; [ -s $START ] || { START=$K/merges/ramp_std_33500.pt; SN=ramp_std_33500; }; [ -s $START ] || { START=$K/merges/ramp21000_to_32500.pt; SN=ramp21000_to_32500; }
say "RL start model: $SN"
W=3 bash $K/eval_h200.sh $SN $START; say "eval $SN: $(tail -1 $K/evals/SUMMARY.log | cut -c1-900)"
if [ -s $K/r33500_anneal_h200/step_0033600.pt ]; then W=3 bash $K/eval_h200.sh anneal33600 $K/r33500_anneal_h200/step_0033600.pt; say "eval anneal33600: $(tail -1 $K/evals/SUMMARY.log | cut -c1-900)"
  $PY $K/cmp_evals.py $SN anneal33600 >> $L 2>&1; fi
RL_EPOCHS=4 $PY $K/rl/rl_build_rows.py /opt/uh_results_live/opt_uh/bench/rl $K/rl/rows_r1 >> $L 2>&1 || { say "RL rows FAILED"; exit 1; }
mkdir -p $K/ckpt_rl/r1; [ -s $K/ckpt_rl/r1/step_0033500.pt ] || /opt/te-venv/bin/python $K/rl/make_rl_start.py $K/ckpt/step_0033500.pt $START $K/ckpt_rl/r1/step_0033500.pt >> $L 2>&1 || { say "RL start checkpoint FAILED"; exit 1; }
until gpu_free; do sleep 10; done
SRC_CK=$K/ckpt_rl/r1/step_0033500.pt MODE=rl RL_TAG=A RL_ROWS=$K/rl/rows_r1/rows.u16 RL_EVERY=2 RL_STEPS=50 RL_ACCUM=8 RL_LR=4e-5 bash $K/run_rl.sh > $K/rl/runA.out 2>&1; say "RL run A rc=$? $(grep -a step_audit $K/r33500_rl_h200_A/log.jsonl | tail -1 | cut -c40-150)"
until gpu_free; do sleep 10; done
if [ -s $K/r33500_rl_h200_A/step_0033550.pt ]; then W=3 bash $K/eval_h200.sh rlA $K/r33500_rl_h200_A/step_0033550.pt; say "eval rlA: $(tail -1 $K/evals/SUMMARY.log | cut -c1-900)"
  $PY $K/cmp_evals.py $SN rlA >> $L 2>&1; else say "RL run A left no checkpoint: $(tail -3 $K/r33500_rl_h200_A.log | cut -c1-300)"; fi
say ROUND1_DONE
