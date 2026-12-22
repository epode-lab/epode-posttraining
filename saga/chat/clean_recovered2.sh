#!/bin/bash
# N2 samples dropped as 'loop' by the per-item-heading false positive (fixed 2026-11-27 01:30 in distill_gen_en.py: headings and a
# repeat threshold of 5 for 4-item tasks) are re-judged with the current gates (recover_drops.py), then converted into their own
# domains en500rec2_<task>, built and decontaminated into reels_en500c like the other phases. Runs after N2's own cleaning.
source /opt/saga_loop/code/env.sh; set -u
O=/opt/saga_loop/distill/out; D=$O/recovered; SH=$L/kshards4; R1=$L/reels_en500_REC2; R2=$L/reels_en500c; LG=$L/logs/clean_en500.log
CPU="taskset -c 86-171,258-343"; TOK=/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json
until grep -q "REELS+DECON N2 done" $LG; do sleep 60; done
$CPU python3 /opt/saga_loop/distill/recover_drops.py $O/en500_N2.jsonl.drops $D/rec_N2.jsonl >> $LG 2>&1
PREFIX=en500rec2_ $CPU python3 $L/code/conv_en500.py $D/rec_N2.jsonl >> $LG 2>&1
EXTRA=""; for d in $SH/en500rec2_*/; do [ -d "$d" ] || continue; n=$(basename $d); EXTRA="${EXTRA:+$EXTRA,}$n=$d/part_*.jsonl"; done
if [ -n "$EXTRA" ]; then
  nice -n 10 $CPU $PY_TRAIN $L/code/build_reels_q.py --out $R1 --tokenizer $TOK --workers 80 --domains '' --extra "$EXTRA" >> $LG 2>&1
  nice -n 10 $CPU $PY_TRAIN $L/code/decon_clean_s5.py $R1 $R2 64 >> $LG 2>&1 && mv $R2/_decon_s5.json $R2/_decon_REC2.json
fi
echo "$(date -u +%T) REELS+DECON REC2 done" >> $LG
