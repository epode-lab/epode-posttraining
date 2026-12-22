#!/bin/bash
# rl_round9.sh (H200, 2026-12-16 09:15 UTC): are the newly built data sets learnable, and do they cost anything? Same recipe as run
# H of round 7 (single checkpoint 33500, 100 steps of 256 rows, one row in 16 from the new data, LR 4e-4), whose control Hc (no extra
# rows) is evaluated: GSM8K 50.87, HumanEval 33.54, MBPP 40.0, BoolQ 68.62, 19-metric mean 59.95.
#   R: rows = program-verified reasoning documents (rg_v2 train, 1,600 rows, no repetition)
#   U: rows = curated human-written documents (MathNet 45 %, Codeforces editorials 35 %, LeetCode explanations 20 %)
# For the start model, H, R and U: accuracy on 390 held-out generated reasoning problems (rg_eval.py); for R and U the 19 standard
# metrics against Hc and the Chinese punctuation probe. The full checkpoint of a finished arm is deleted after its eval export exists
# (proxy runs; /opt has 183 GB free and each checkpoint is 86 GB); deletions go to DELETION_LOG.txt. Log rl/round9.log
set -u; K=/opt/h200_run; L=$K/rl/round9.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python; B=/opt/newdata/build_20261216
gpu_free(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_gpu(){ until gpu_free; do sleep 10; done; sleep 5; until gpu_free; do sleep 10; done; }
rge(){ name=$1; f=$2; wait_gpu; mkdir -p $K/evals/$name; ( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh CUDA_VISIBLE_DEVICES=0
    $PY $B/reason_gen/rg_eval.py $f /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $B/rg_v2/heldout.jsonl $K/evals/$name/rg_eval.json > $K/evals/$name/rg_eval.log 2>&1 )
  say "rg_eval $name: $(grep -h '^RGEVAL' $K/evals/$name/rg_eval.log | cut -c1-420)"; }
zhp(){ name=$1; f=$2; wait_gpu; ( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh CUDA_VISIBLE_DEVICES=0
    $PY $K/rl/zh_punct_probe.py $f /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $K/evals/zhprobe/$name.json > $K/evals/zhprobe/$name.log 2>&1 )
  say "zhprobe $name: $(grep -h '^NEXT bare\|^GEN bare' $K/evals/zhprobe/$name.log | cut -c1-200 | tr '\n' ' ')"; }
arm(){ tag=$1; rows=$2; wait_gpu
  SRC_CK=$K/ckpt/step_0033500.pt MODE=rl RL_TAG=$tag RL_ROWS=$rows RL_EVERY=16 RL_STEPS=100 RL_ACCUM=64 RL_LR=4e-4 bash $K/run_rl.sh > $K/rl/run$tag.out 2>&1
  say "run $tag rc=$? $(grep -a step_audit $K/r33500_rl_h200_$tag/log.jsonl | tail -1 | cut -c40-110)"; ck=$K/r33500_rl_h200_$tag/step_0033600.pt; wait_gpu
  [ -s $ck ] || { say "run $tag left no checkpoint: $(tail -2 $K/rl/run$tag.out | cut -c1-300)"; return; }
  W=3 bash $K/eval_h200.sh rl$tag $ck; say "eval rl$tag: $(tail -1 $K/evals/SUMMARY.log | cut -c1-200)"; $PY $K/cmp_evals.py single33500 rlHc rlH rl$tag >> $L 2>&1
  rge rl$tag $K/evals/rl$tag/model.pt; zhp rl$tag $K/evals/rl$tag/model.pt
  if [ -s $K/evals/rl$tag/model.pt ]; then s=$(du -h $ck | cut -f1); rm -f $ck && echo "$(date -u +%FT%TZ) deleted $ck ($s): proxy run $tag of round 9, evaluated, eval export kept; reason: disk for the next arm" >> $K/DELETION_LOG.txt; fi; }
say "round 9 starts"
taskset -c 12-15 $PY $K/rl/rows_from_docs.py $K/rl/rows_R 1600 9 $B/rg_v2/train.jsonl:1.0 >> $L 2>&1
taskset -c 12-15 $PY $K/rl/rows_from_docs.py $K/rl/rows_U 1600 9 $B/docs/mathnet.jsonl:0.45 $B/docs/codeforces.jsonl:0.35 $B/docs/leetcode.jsonl:0.20 >> $L 2>&1
rge single33500 $K/evals/single33500/model.pt; rge rlH $K/evals/rlH/model.pt
arm R $K/rl/rows_R/rows.u16
arm U $K/rl/rows_U/rows.u16
say ROUND9_DONE
