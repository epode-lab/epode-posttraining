#!/bin/bash
# Reordered CPT / special-token schedule (2026-11-27 08:15.
# E2's trainer keeps running (detached from the old en_cpt.sh); when it has finished: E2 candidates are written, the special-token
# test runs from x24q (tokfix_x24q.sh), then en_cpt_rest.sh evaluates E2, trains / evaluates E3 and writes the decision
# (EN_CPT_DONE -> soup_sweep.sh -> chat_tokfix.sh -> sft3_dpo3.sh as before).
source /opt/saga_loop/code/env.sh
LG=$L/logs/en_cpt.log; FIN=$L/runs/encpt_E2/step_0000400.pt; E=$L/runs/encpt_E2_eval
until [ -s $FIN ] && ! pgrep -f "train_text13_experiment.py.*encpt_E2" > /dev/null; do sleep 30; done
echo "$(date -u +%T) ENCPT E2 trained (reordered: special-token test next, then E2 evals + E3)" >> $LG
bash $L/code/tokfix_x24q.sh > $L/logs/tokfix_x24q.nohup 2>&1
exec bash $L/code/en_cpt_rest.sh
