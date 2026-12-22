#!/bin/bash
# rl_round5.sh (H200, 2026-12-16 00:40 UTC): see the block below. Functions are those of rl_round3.sh, whose header follows.
# rl_round3.sh (H200, 2026-12-16 23:20 UTC). Run A (LR 4e-5, 50 steps) changed nothing beyond noise: the total update was only about
# 3 pretraining steps' worth. Round 2 is stopped after run B's training (its bash is killed; the trainer finishes on its own); this
# script takes over: evaluate B; add a low-noise metric (sampled accuracy: GSM8K and HumanEval, 8 samples per problem, passk.py) for
# the start model and every run; evaluate the two merge+anneal mixes; then much stronger RL runs at the pretraining LR:
# D: LR 4e-4 -> 4e-5, 100 steps (1.5 passes over the RL rows); E: LR 4e-4, 250 steps (about 3.7 passes). Log rl/round3.log
set -u; K=/opt/h200_run; L=$K/rl/round5.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python; SN=ramp_steep_33500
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
# ---- round 5 ----
# Results so far: D (LR 4e-4, 100 steps) raised sampled GSM8K accuracy 46.2 -> 51.2 but lost on greedy and general metrics; the control
# run without RL rows lost much more (GSM8K 48.45, BoolQ 63.98): 100 small-batch steps at the full LR destroy what merging gave.
# The task vector ramp_steep + (D - Dc) also lost (GSM8K 51.02, mean 61.27 vs 62.48): the difference of two noisy runs is mostly noise
# (3.9% of the weight norm). Remedy tried here: same total update as D, but 10x lower LR over 10x more steps (noise falls about 3x
# for the same signal), and the trajectory is averaged: F = LR 4e-5, 1000 steps, saves every 250; evaluated: the last checkpoint and
# the uniform average of the 4 saves. Before F: the two merge+anneal mixes (12 min).
# round 5b (00:55 UTC): first the official MMLU-Pro (local likelihood task lmmlu_pro, 5-shot) of the best model;
# then run F as planned. The mixes are done (mixA flat, mixB slightly worse).
mkdir -p /opt/hf_home/hub; [ -e /opt/hf_home/hub/datasets--TIGER-Lab--MMLU-Pro ] || ln -s /opt/hf_home_uh/hub/datasets--TIGER-Lab--MMLU-Pro /opt/hf_home/hub/datasets--TIGER-Lab--MMLU-Pro
printf 'lmmlupro5\tlmmlu_pro\t5\tauto\t64\t/opt/flag_eval/lm_tasks\t0\tMMLU-Pro 5-shot (official local likelihood task)\n' > $K/lmmlupro_unit.tsv
rm -f $K/evals/ramp_steep_33500/units/lmmlupro5.log; rmdir $K/evals/ramp_steep_33500/claim/lmmlupro5 2>/dev/null
wait_gpu; W=1 bash $K/eval_h200.sh ramp_steep_33500 $K/merges/ramp_steep.pt $K/lmmlupro_unit.tsv
say "LMMLUPRO ramp_steep_33500: $(grep -h '^FLAGEVAL' $K/evals/ramp_steep_33500/units/lmmlupro5.log | grep -v DONE | cut -c1-300 | tr '\n' ' ')"
wait_gpu
SRC_CK=$K/ckpt_rl/r1/step_0033500.pt MODE=rl RL_TAG=F RL_ROWS=$K/rl/rows_r2/rows.u16 RL_EVERY=2 RL_STEPS=1000 RL_SAVE=250 RL_ACCUM=8 RL_LR=4e-5 bash $K/run_rl.sh > $K/rl/runF.out 2>&1
say "RL run F (1000 steps, LR 4e-5, saves every 250) rc=$? $(grep -a step_audit $K/r33500_rl_h200_F/log.jsonl | tail -1 | cut -c40-150)"
mkdir -p $K/evals/rlF_parts; W=""
for s in 33750 34000 34250 34500; do c=$K/r33500_rl_h200_F/step_00$s.pt; [ -s $c ] || continue
  $PY /opt/uh_results_live/opt_uh/export_single_eval.py $c $K/evals/rlF_parts/e$s.pt >> $L 2>&1 && W="$W $K/evals/rlF_parts/e$s.pt"; done
n=$(echo $W | wc -w); say "F exports: $n"
if [ $n -ge 2 ]; then taskset -c 0-23 $PY /opt/flag_eval/avg_weighted.py $K/merges/rlF_avg.pt $(for f in $W; do echo -n "$f:$(python3 -c "print(1/$n)") "; done) >> $L 2>&1; fi
wait_gpu; [ -s $K/evals/rlF_parts/e34500.pt ] && { W=3 bash $K/eval_h200.sh rlF_last $K/evals/rlF_parts/e34500.pt; say "eval rlF_last: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; }
wait_gpu; [ -s $K/merges/rlF_avg.pt ] && { W=3 bash $K/eval_h200.sh rlF_avg $K/merges/rlF_avg.pt; say "eval rlF_avg: $(tail -1 $K/evals/SUMMARY.log | cut -c1-300)"; }
$PY $K/cmp_evals.py $SN rlD rlF_last rlF_avg >> $L 2>&1
[ -s $K/merges/rlF_avg.pt ] && passk rlF_avg $K/merges/rlF_avg.pt
say ROUND5_DONE
