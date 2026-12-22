#!/bin/bash
# rl_round2.sh (H200, 2026-12-16): runs after rl_round1.sh (ROUND1_DONE) only if run A left a checkpoint: two more settings from the
# same start, so the GPU keeps working between checks. B: higher LR (1e-4 -> 1e-5), 50 steps. C: as A (4e-5) but 125 steps
# (about 2.5 passes over the RL rows instead of 1). Rows are rebuilt first from everything pulled from uh (hard-problem and
# rewritten-question samples arrived after round 1 began). Each run is evaluated and compared with the start model.
set -u; K=/opt/h200_run; L=$K/rl/round2.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python
gpu_free(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
until grep -q ROUND1_DONE $K/rl/round1.log 2>/dev/null; do sleep 30; done
[ -s $K/r33500_rl_h200_A/step_0033550.pt ] || { say "run A left no checkpoint - round 2 not started (fix round 1 first)"; exit 1; }
SN=$(grep "RL start model:" $K/rl/round1.log | tail -1 | sed 's/.*RL start model: //')
RL_EPOCHS=6 $PY $K/rl/rl_build_rows.py /opt/uh_results_live/opt_uh/bench/rl $K/rl/rows_r2 >> $L 2>&1 || { say "RL rows r2 FAILED"; exit 1; }
run(){ tag=$1; steps=$2; lr=$3; until gpu_free; do sleep 10; done
  SRC_CK=$K/ckpt_rl/r1/step_0033500.pt MODE=rl RL_TAG=$tag RL_ROWS=$K/rl/rows_r2/rows.u16 RL_EVERY=2 RL_STEPS=$steps RL_ACCUM=8 RL_LR=$lr bash $K/run_rl.sh > $K/rl/run$tag.out 2>&1
  say "RL run $tag rc=$? $(grep -a step_audit $K/r33500_rl_h200_$tag/log.jsonl | tail -1 | cut -c40-150)"; until gpu_free; do sleep 10; done
  ck=$K/r33500_rl_h200_$tag/step_00$((33500 + steps)).pt
  if [ -s $ck ]; then W=3 bash $K/eval_h200.sh rl$tag $ck; say "eval rl$tag: $(tail -1 $K/evals/SUMMARY.log | cut -c1-900)"; $PY $K/cmp_evals.py $SN rlA rl$tag >> $L 2>&1
  else say "RL run $tag left no checkpoint: $(tail -2 $K/r33500_rl_h200_$tag.log | cut -c1-300)"; fi; }
run B 50 1e-4
run C 125 4e-5
say ROUND2_DONE
