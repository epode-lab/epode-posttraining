#!/bin/bash
# Expert capability map (2026-11-28: after the code push, map SFT v5 (the pruning base) per domain --
# knowledge / maths / code / NLI / IF / general text -- with first-order attribution + Fisher, checked by real ablation of
# the top-10 and 10 random experts per domain. The pruning run (prune.sh) waits for this and protects the experts whose
# removal hurts knowledge / general / code / maths most.
L=/opt/saga_loop; LG=$L/logs/expmap.log; RC=/opt/keyframe-v12-20261106/runs17/chat
until grep -q CODEUP_DONE $L/logs/codeup.log 2>/dev/null; do sleep 30; done
[ -s /dev/shm/hfx/sft5_x24q/config.json ] || { echo "$(date -u +%T) EXPMAP sft5 export missing" >> $LG; exit 1; }
cd $RC; /opt/vllm-venv/bin/python $L/code/expert_map.py /dev/shm/hfx/sft5_x24q /opt/saga_chat/data/prune/expmap_sft5.json --n 160 --ablate 10 --maxlen 1536 2>&1 | grep -E "PROBES|EXPMAP" >> $LG
