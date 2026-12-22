#!/bin/bash
# rl_round4.sh (H200, 2026-12-16 00:00 UTC): see the block below. Functions are those of rl_round3.sh, whose header follows.
# rl_round3.sh (H200, 2026-12-16 23:20 UTC). Run A (LR 4e-5, 50 steps) changed nothing beyond noise: the total update was only about
# 3 pretraining steps' worth. Round 2 is stopped after run B's training (its bash is killed; the trainer finishes on its own); this
# script takes over: evaluate B; add a low-noise metric (sampled accuracy: GSM8K and HumanEval, 8 samples per problem, passk.py) for
# the start model and every run; evaluate the two merge+anneal mixes; then much stronger RL runs at the pretraining LR:
# D: LR 4e-4 -> 4e-5, 100 steps (1.5 passes over the RL rows); E: LR 4e-4, 250 steps (about 3.7 passes). Log rl/round3.log
set -u; K=/opt/h200_run; L=$K/rl/round4.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python; SN=ramp_steep_33500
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
# ---- round 4 ----
# Run D (LR 4e-4, 100 steps) LOST against the start model: GSM8K 52.99 (54.97), HumanEval 34.76 (41.46), BoolQ -3.7, Winogrande -2.2;
# only MBPP rose (48.0). Continued training from the merged weights throws away part of what merging gave (single checkpoints are
# at GSM8K ~50.5, the merge at ~55), and that loss is larger than what the RL rows add. So the RL effect is isolated and added to the
# merged model instead (task vector): control run Dc = same start, steps, LR and data stream but no RL rows;
# tv = ramp_steep + alpha * (D - Dc) from the fp32 checkpoints (tv_merge.py). Run E is dropped. Then the two merge+anneal mixes.
ctrl(){ tag=$1; steps=$2; lr=$3; wait_gpu
  SRC_CK=$K/ckpt_rl/r1/step_0033500.pt MODE=rl RL_TAG=$tag RL_ROWS=/opt/fd1t/fmt_v4_1/rows.u16 RL_EVERY=250 RL_STEPS=$steps RL_ACCUM=8 RL_LR=$lr bash $K/run_rl.sh > $K/rl/run$tag.out 2>&1
  say "control run $tag (steps $steps, LR $lr, no RL rows) rc=$? $(grep -a step_audit $K/r33500_rl_h200_$tag/log.jsonl | tail -1 | cut -c40-150)"; }
tv(){ name=$1; rl=$2; ct=$3; alpha=$4; taskset -c 0-23 /opt/te-venv/bin/python $K/rl/tv_merge.py $K/merges/ramp_steep.pt $rl $ct $alpha $K/merges/$name.pt >> $L 2>&1 || { say "$name TV FAILED"; return; }
  wait_gpu; W=3 bash $K/eval_h200.sh $name $K/merges/$name.pt; say "eval $name: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; $PY $K/cmp_evals.py $SN rlD $name >> $L 2>&1; passk $name $K/merges/$name.pt; }
until ! pgrep -f "eval_h200.sh rlD" > /dev/null; do sleep 10; done
say "eval rlD: $(grep ' rlD ' $K/evals/SUMMARY.log | tail -1 | cut -c1-300)"; $PY $K/cmp_evals.py $SN rlB rlD >> $L 2>&1
passk rlD $K/evals/rlD/model.pt
ctrl Dc 100 4e-4
wait_gpu; W=3 bash $K/eval_h200.sh rlDc $K/r33500_rl_h200_Dc/step_0033600.pt; say "eval rlDc: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; $PY $K/cmp_evals.py $SN rlD rlDc >> $L 2>&1
tv tvD10 $K/r33500_rl_h200_D/step_0033600.pt $K/r33500_rl_h200_Dc/step_0033600.pt 1.0
tv tvD05 $K/r33500_rl_h200_D/step_0033600.pt $K/r33500_rl_h200_Dc/step_0033600.pt 0.5
for m in mixA mixB; do wait_gpu; W=3 bash $K/eval_h200.sh $m $K/merges/$m.pt; say "eval $m: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; done; $PY $K/cmp_evals.py $SN mixA mixB >> $L 2>&1
say ROUND4_DONE
