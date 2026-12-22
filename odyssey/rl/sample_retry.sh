#!/bin/bash
# sample_retry.sh (RTX PRO 6000 pod, 2026-12-16): the r4 sampler lost math_train to a CUDA out-of-memory error (it shares the GPU
# with a wide-eval worker; 192 rows of 4-shot MATH prompts with 384 new tokens did not fit). When the r4 sampler has ended, run the
# MATH tasks again with 96 rows per batch into the same directory (problems already written are kept; the row builder takes the last
# record per problem). At most 5 hours.
K=/opt/h200_run; S=$K/rl/samples_r4; PY=/opt/omni-tide-20261102/.venv/bin/python
while pgrep -f "^/opt/omni-tide-20261102/.venv/bin/python /opt/h200_run/rl/rl_sample3.py" > /dev/null; do sleep 30; done
mv $K/rl/SAMPLER_ENV $K/rl/SAMPLER_ENV.r4_first
cat > $K/rl/SAMPLER_ENV <<'E'
RL_TASKS=math_train,metamath_math
RL_N_MATH_TRAIN=0
RL_K_MATH_TRAIN=6
RL_N_METAMATH_MATH=20000
RL_K_METAMATH_MATH=4
RL_ROWS=96
E
( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 HF_ALLOW_CODE_EVAL=1 CUDA_VISIBLE_DEVICES=0 RL_STOP_AT=$(( $(date +%s) + 18000 ))
  cd /opt/tmp && $PY $K/rl/rl_sample3.py $K/evals/rlH/model.pt /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $S > $S/sample_retry.log 2>&1 )
echo "$(date -u +%FT%TZ) sampling r4 retry: $(grep -h '^RLSAMPLE' $S/sample_retry.log | cut -c1-200 | tr '\n' ' ')" >> /opt/deep_eval/deep.log
