#!/bin/bash
# rl_round6.sh (H200, 2026-12-16 01:15 UTC): see the block below. Functions are those of rl_round3.sh, whose header follows.
# rl_round3.sh (H200, 2026-12-16 23:20 UTC). Run A (LR 4e-5, 50 steps) changed nothing beyond noise: the total update was only about
# 3 pretraining steps' worth. Round 2 is stopped after run B's training (its bash is killed; the trainer finishes on its own); this
# script takes over: evaluate B; add a low-noise metric (sampled accuracy: GSM8K and HumanEval, 8 samples per problem, passk.py) for
# the start model and every run; evaluate the two merge+anneal mixes; then much stronger RL runs at the pretraining LR:
# D: LR 4e-4 -> 4e-5, 100 steps (1.5 passes over the RL rows); E: LR 4e-4, 250 steps (about 3.7 passes). Log rl/round3.log
set -u; K=/opt/h200_run; L=$K/rl/round6.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python; SN=single33500
gpu_free(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_gpu(){ until gpu_free; do sleep 10; done; sleep 5; until gpu_free; do sleep 10; done; }
passk(){ name=$1; f=$2; wait_gpu; ( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh HF_ALLOW_CODE_EVAL=1 CUDA_VISIBLE_DEVICES=0 PK_K=8 PK_ROWS=512
    $PY /opt/uh_results_live/opt_uh/bench/passk.py $f /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $K/evals/$name/passk8.json > $K/evals/$name/passk8.log 2>&1 )
  say "passk8 $name: $(grep -h '^PASSK ' $K/evals/$name/passk8.log | cut -c1-330 | tr '\n' ' ')"; }
evalrun(){ tag=$1; steps=$2; ck=$K/r33500_rl_h200_$tag/step_00$((33500 + steps)).pt; wait_gpu
  if [ -s $ck ]; then W=3 bash $K/eval_h200.sh rl$tag $ck; say "eval rl$tag: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; $PY $K/cmp_evals.py $SN rlA rl$tag >> $L 2>&1; passk rl$tag $K/evals/rl$tag/model.pt
  else say "RL run $tag left no checkpoint: $(tail -2 $K/r33500_rl_h200_$tag.log | cut -c1-300)"; fi; }
run(){ tag=$1; steps=$2; lr=$3; every=${4:-2}; wait_gpu
  SRC_CK=$K/ckpt_rl/r1/step_0033500.pt MODE=rl RL_TAG=$tag RL_ROWS=$K/rl/rows_r2/rows.u16 RL_EVERY=$every RL_STEPS=$steps RL_ACCUM=8 RL_LR=$lr bash $K/run_rl.sh > $K/rl/run$tag.out 2>&1
  say "RL run $tag (steps $steps, LR $lr, every $every) rc=$? $(grep -a step_audit $K/r33500_rl_h200_$tag/log.jsonl | tail -1 | cut -c40-150)"; evalrun $tag $steps; }
# ---- round 6 (try RL on the best single checkpoint instead of the merge) ----
# The merged model loses its averaging gain as soon as it is trained further; a single checkpoint has no such gain to lose. Start =
# the real trainer checkpoint step_0033500.pt (its own optimizer state), the only full checkpoint on this pod and the newest one.
# G: RL rows in every second row, LR 4e-4 (the run's own LR), 100 steps of 32 rows -> evaluated against the checkpoint itself
# (evals/single33500, already measured: GSM8K 50.49, HumanEval 37.20, MBPP 39.2, 19-metric mean 60.72). Gc: the same without RL rows.
# Then the sampled-accuracy metric for G and for the start checkpoint. Run F (long low-LR run from the merge) was stopped for this.
runS(){ tag=$1; rows=$2; every=$3; steps=$4; lr=$5; wait_gpu
  SRC_CK=$K/ckpt/step_0033500.pt MODE=rl RL_TAG=$tag RL_ROWS=$rows RL_EVERY=$every RL_STEPS=$steps RL_ACCUM=8 RL_LR=$lr bash $K/run_rl.sh > $K/rl/run$tag.out 2>&1
  say "run $tag from the single checkpoint (steps $steps, LR $lr, RL every $every) rc=$? $(grep -a step_audit $K/r33500_rl_h200_$tag/log.jsonl | tail -1 | cut -c40-150)"
  ck=$K/r33500_rl_h200_$tag/step_00$((33500 + steps)).pt; wait_gpu
  if [ -s $ck ]; then W=3 bash $K/eval_h200.sh rl$tag $ck; say "eval rl$tag: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; else say "run $tag left no checkpoint: $(tail -2 $K/r33500_rl_h200_$tag.log | cut -c1-300)"; fi; }
runS G $K/rl/rows_r2/rows.u16 2 100 4e-4
$PY $K/cmp_evals.py single33500 rlG ramp_steep_33500 >> $L 2>&1
runS Gc /opt/fd1t/fmt_v4_1/rows.u16 250 100 4e-4
$PY $K/cmp_evals.py single33500 rlGc rlG >> $L 2>&1
[ -s $K/evals/rlG/model.pt ] && passk rlG $K/evals/rlG/model.pt
[ -s $K/evals/single33500/model.pt ] || $PY /opt/uh_results_live/opt_uh/export_single_eval.py $K/ckpt/step_0033500.pt $K/evals/single33500/model.pt >> $L 2>&1
passk single33500 $K/evals/single33500/model.pt
say ROUND6_DONE
