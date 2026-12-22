#!/bin/bash
# Start DPO round 2 as soon as v3m+'s core evaluation row is written (2026-11-27: the chat-suite step of the
# evaluation (MT-Bench gen + judge) is skipped here -- it collided with other vLLM starts before and is run for the final pick --
# so the v3m+ driver is stopped by PID after its row, and V3MP_DONE is written for dpo4.sh.
L=/opt/saga_loop; LG=$L/logs/v3mplus.log
until grep -q 'row {"name": "v3mp_x24q"' $LG; do sleep 15; done
P=$(ps -eo pid,args | grep -E "^ *[0-9]+ bash v3mplus.sh" | awk '{print $1}')
for p in $P; do for c in $(ps -eo pid,ppid | awk -v q=$p '$2==q {print $1}'); do kill $c; done; kill $p; done
sleep 3; for c in $(ps -eo pid,args | grep -E "chat_eval.py (gen|score|judge) v3mp_x24q" | grep -v grep | awk '{print $1}'); do kill $c; done
echo "$(date -u +%T) V3MP V3MP_DONE (chat-suite step skipped; run for the final pick)" >> $LG
