#!/bin/bash
# Recovered samples (dropped by the old loop/ending gates, re-judged by recover_drops.py) -> own domains en500rec_<task> ->
# builder (13-gram decon, quality gate) -> second-stage decon into reels_en500c. Waits until the K phase is fully cleaned so
# the shared dedup state (kshards4/_seen.md5) is never written by two converters at once. (2026-11-27)
source /opt/saga_loop/code/env.sh; set -u
D=/opt/saga_loop/distill/out/recovered; SH=$L/kshards4; R1=$L/reels_en500_REC; R2=$L/reels_en500c; LG=$L/logs/clean_en500.log
CPU="taskset -c 86-171,258-343"; TOK=/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json
until grep -q "REELS+DECON K done" $LG; do sleep 60; done
PREFIX=en500rec_ $CPU python3 $L/code/conv_en500.py $D/rec_K.jsonl $D/rec_N1.ver.jsonl >> $LG 2>&1
EXTRA=""; for d in $SH/en500rec_*/; do n=$(basename $d); EXTRA="${EXTRA:+$EXTRA,}$n=$d/part_*.jsonl"; done
nice -n 10 $CPU $PY_TRAIN $L/code/build_reels_q.py --out $R1 --tokenizer $TOK --workers 60 --domains '' --extra "$EXTRA" >> $LG 2>&1
nice -n 10 $CPU $PY_TRAIN $L/code/decon_clean_s5.py $R1 $R2 32 >> $LG 2>&1 && mv $R2/_decon_s5.json $R2/_decon_REC.json
echo "$(date -u +%T) REELS+DECON REC done" >> $LG
