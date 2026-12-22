#!/bin/bash
# rl_round7.sh (H200, 2026-12-16 05:35 UTC): see the block below. Functions are those of rl_round3.sh, whose header follows.
# rl_round3.sh (H200, 2026-12-16 23:20 UTC). Run A (LR 4e-5, 50 steps) changed nothing beyond noise: the total update was only about
# 3 pretraining steps' worth. Round 2 is stopped after run B's training (its bash is killed; the trainer finishes on its own); this
# script takes over: evaluate B; add a low-noise metric (sampled accuracy: GSM8K and HumanEval, 8 samples per problem, passk.py) for
# the start model and every run; evaluate the two merge+anneal mixes; then much stronger RL runs at the pretraining LR:
# D: LR 4e-4 -> 4e-5, 100 steps (1.5 passes over the RL rows); E: LR 4e-4, 250 steps (about 3.7 passes). Log rl/round3.log
set -u; K=/opt/h200_run; L=$K/rl/round7.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python; SN=single33500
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
# ---- round 7 ----
# Round 6 on the single checkpoint 33500: RL rows raised sampled GSM8K accuracy 41.8 -> 51.3 and greedy 50.5 -> 52.0, MBPP 39.2 -> 42.4,
# but 100 steps of 32 rows (1/32 of a normal step) hurt the general metrics even without RL rows (control: mean -1.3, BoolQ -14).
# Test of that reading: the same RL dose in 8x larger steps. H: accum 64 (256 rows = 1.05M tokens per step, a quarter of a normal
# step), one row in 16 is an RL row (16 RL rows per step as in G), LR 4e-4, 100 steps. Expected if the small batch was the cause:
# the RL gain stays and the general metrics hold. About 40 minutes of training.
wait_gpu
SRC_CK=$K/ckpt/step_0033500.pt MODE=rl RL_TAG=H RL_ROWS=$K/rl/rows_r2/rows.u16 RL_EVERY=16 RL_STEPS=100 RL_ACCUM=64 RL_LR=4e-4 bash $K/run_rl.sh > $K/rl/runH.out 2>&1
say "run H from the single checkpoint (100 steps of 256 rows, LR 4e-4, RL every 16) rc=$? $(grep -a step_audit $K/r33500_rl_h200_H/log.jsonl | tail -1 | cut -c40-150)"
wait_gpu; ck=$K/r33500_rl_h200_H/step_0033600.pt
if [ -s $ck ]; then W=3 bash $K/eval_h200.sh rlH $ck; say "eval rlH: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; $PY $K/cmp_evals.py single33500 rlGc rlG rlH >> $L 2>&1; passk rlH $K/evals/rlH/model.pt
else say "run H left no checkpoint: $(tail -2 $K/r33500_rl_h200_H.log | cut -c1-300)"; fi
say ROUND7_DONE
