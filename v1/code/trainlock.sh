#!/bin/bash
# trainlock.sh NEED_GB CMD... (H100, 2026-12-20): training jobs run one at a time (flock on logs/train.lock), and a job takes the lock only
# while NEED_GB of GPU memory is free, so a big waiting job never blocks a smaller one that fits. Added after four runs died of
# out-of-memory with five jobs on one GPU. Each run is logged in logs/trainlock.log; a failed run's log is kept as <log>.fail_<time>.
NEED=$1; shift; L=/opt/posttrain_v1/logs/trainlock.log
freegb(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | awk -F', ' '{print int(($1-$2)/1024)}'; }
while :; do
  until [ "$(freegb)" -ge $NEED ]; do sleep 30; done
  exec 9>/opt/posttrain_v1/logs/train.lock
  if flock -n 9; then [ "$(freegb)" -ge $NEED ] && break; flock -u 9; fi
  exec 9>&-; sleep $((20 + RANDOM % 20))
done
OUT=$(readlink /proc/$$/fd/1); echo "$(date -u +%FT%TZ) start (need $NEED GB, free $(freegb) GB): $* > $OUT" >> $L
"$@"; rc=$?
echo "$(date -u +%FT%TZ) end rc=$rc: $(echo $* | cut -c1-120)" >> $L
[ $rc = 0 ] || { [ -f "$OUT" ] && cp "$OUT" "$OUT.fail_$(date -u +%H%M%S)"; }
exit $rc
