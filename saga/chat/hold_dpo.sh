#!/bin/bash
# Hold the old DPO v3. Lets sft3_dpo3.sh finish the SFT v3
# evaluation (SFT3_DONE), then stops that driver and its DPO sampling child by PID before the general-purpose DPO data is built.
LG=/opt/saga_loop/logs/sft3_dpo3.log
P=$(ps -eo pid,args | grep -E "^ *[0-9]+ bash sft3_dpo3.sh" | awk '{print $1}')
[ -n "$P" ] || { echo "$(date -u +%T) HOLD no sft3_dpo3 driver" >> $LG; exit 0; }
until grep -q SFT3_DONE $LG; do sleep 5; done
kill $P
for c in $(ps -eo pid,ppid,args | awk -v p=$P '$2==p {print $1}'); do kill $c; done
sleep 3; for c in $(ps -eo pid,args | grep -E "dpo_sample.py .*samples3/s3" | grep -v grep | awk '{print $1}'); do kill $c; done
echo "$(date -u +%T) HOLD old DPO v3 stopped after SFT3_DONE (driver $P); maths/code DPO v3m follows" >> $LG
