#!/bin/bash
# merge_if_pairs.sh note|verse: add the instruction-following pairs (if_stage.sh) to the family's first DPO round.
# Waits until that DPO has started and the IF pairs exist, appends + shuffles the pair file, then stops the running DPO process;
# family_round23.sh retries the DPO after 60 s and then reads the merged pair file.
cd /opt/posttrain_v1; F=$1; L=pipeline.log
until [ -f runs/2${F}_dpo.log ] && grep -q "\[$F if\] IF_PAIRS_READY" $L; do sleep 5; done
[ -f runs/2${F}_dpo/final/model.safetensors ] && { echo "$(date -u +%FT%TZ) [$F] DPO already finished, IF pairs go to the extra round only" >> $L; exit 0; }
cat data/if_${F}_pairs.jsonl >> data/pairs_${F}.jsonl; shuf --random-source=<(yes 5) data/pairs_${F}.jsonl -o data/pairs_${F}.jsonl
for p in $(pgrep -f "code/dpo_train.py configs/${F}_dpo.json"); do kill $p; done
echo "$(date -u +%FT%TZ) [$F] DPO restarted with $(wc -l < data/pairs_${F}.jsonl) pairs (error-mining + instruction-following)" >> $L
