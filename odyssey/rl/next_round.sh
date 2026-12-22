#!/bin/bash
# next_round.sh (RTX PRO 6000 pod, 2026-12-16): hand-over to RL round 4. Waits until the H200 has finished round 3 (ROUND10_DONE in its
# round10.log), then: stops the r4 sampler here (its records are written per problem, nothing is lost), builds rows_r4 (6,400 rows:
# verified samples old and new in five answer formats + 20 % reasoning corpus v4 + 10 % benchmark TRAIN splits), copies rows, the v4
# held-out set and the scorer to the H200, starts rl_round11.sh there, and hands this pod's GPU to the wide evaluation
# (/opt/deep_eval/GPU_FOR_EVAL). Log /opt/h200_run/rl/next_round.log
set -u; K=/opt/h200_run; B=/opt/newdata/build_20261216; L=$K/rl/next_round.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python
SSH="ssh -i ${TRAIN_KEY:?path to the ssh key of the training host} -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=20 -p ${TRAIN_PORT:-22}"; H=${TRAIN_HOST:?user@host of the training machine}; SCP="scp -i ${TRAIN_KEY} -o StrictHostKeyChecking=accept-new -P 12180"
say "waiting for ROUND10_DONE on the H200"
until [ "$($SSH $H 'grep -c ROUND10_DONE /opt/h200_run/rl/round10.log' 2>/dev/null)" = 1 ]; do sleep 60; done; say "H200 round 3 finished"
for p in $(pgrep -f "^/opt/omni-tide-20261102/.venv/bin/python /opt/h200_run/rl/rl_sample3.py"); do kill $p; done; sleep 20
say "sampler stopped; records: $(wc -l $K/rl/samples_r4/*.jsonl | tr '\n' ' ' | cut -c1-300)"
mkdir -p $K/rl/samples_r3h && $SCP $H:/opt/h200_run/rl/samples_r3/synth_fn.jsonl $K/rl/samples_r3h/ >> $L 2>&1
RL_EXTRA="$B/rg_v4/train.jsonl:0.20,$B/docs_clean/bench_train_all.jsonl:0.10" taskset -c 16-25 $PY $K/rl/rl_build_rows3.py $K/rl/rows_r4 6400 /opt/uh_results_live/opt_uh/bench/rl $K/rl/samples_r3h $K/rl/samples_r4 >> $L 2>&1
[ -s $K/rl/rows_r4/rows.u16 ] || { say "rows_r4 build failed"; exit 1; }
$SCP $K/rl/rows_r4/rows.u16 $K/rl/rows_r4/DATA_CARD.json $K/rl/rows_r4/SAMPLES.md $H:/opt/h200_run/rl/rows_r4/ >> $L 2>&1
$SCP $B/rg_v4/heldout.jsonl $H:/opt/newdata/build_20261216/rg_v4/heldout.jsonl >> $L 2>&1; $SCP $B/reason_gen/rg_eval.py $H:/opt/newdata/build_20261216/reason_gen/rg_eval.py >> $L 2>&1
a=$(md5sum $K/rl/rows_r4/rows.u16 | cut -d' ' -f1); b=$($SSH $H "md5sum /opt/h200_run/rl/rows_r4/rows.u16 | cut -d' ' -f1"); [ "$a" = "$b" ] || { say "rows md5 mismatch on the H200 ($a vs $b)"; exit 1; }
[ -f /opt/a40_backup/full/step_0032000.pt.md5ok ] && $SSH $H "touch /opt/h200_run/rl/P6_HAS_A40_FULL_32000"
$SSH $H "nohup setsid bash /opt/h200_run/rl/rl_round11.sh > /opt/h200_run/rl/round11.out 2>&1 < /dev/null &" ; say "rows_r4 on the H200 (md5 $a), round 11 started"
touch /opt/deep_eval/GPU_FOR_EVAL; say "GPU handed to the wide evaluation; NEXT_ROUND_DONE"
