#!/bin/bash
# canto_stage2b.sh (B300): Canto stage 2 with the two trainings one after the other (together they need > 185 GB and collided
# with the Note / Verse runs: the DPO ran out of memory 5 times). Corrective SFT (already running) -> DPO with smaller
# micro-batches -> light evaluation of both -> best -> interpolation 0.5 with Canto-Instruct -> full evaluation of the winner
# -> final pick including the released Canto-Instruct -> best/canto + table.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) [canto] $*" >> $L; }
before(){ [ $(date +%s) -lt $(date -u -d "2026-12-19 $1" +%s) ]; }
W=weights/Canto-3.3B-Instruct; REL=canto_instruct_released
while pgrep -f "code/sft_train.py configs/canto_corr.json" > /dev/null; do sleep 15; done; say "corrective SFT ended: $(grep -c '"event": "done"' runs/4canto_corr/log.jsonl 2>/dev/null) done"
python3 - <<'P'
import json; c = json.load(open("configs/canto_dpo.json")); c.update(micro_bs=2, grad_accum=16); json.dump(c, open("configs/canto_dpo.json", "w"), indent=1)
P
rm -rf runs/4canto_dpo
for try in 1 2 3 4 5 6; do $PY code/dpo_train.py configs/canto_dpo.json > runs/4canto_dpo.log 2>&1 && break; sleep 60; done
say "DPO ended: $(grep -c '"event": "done"' runs/4canto_dpo/log.jsonl 2>/dev/null) done"
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
evl(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; EVAL_LIGHT=1 bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
pick(){ $PY code/select_best.py "$@" --ref $REL 2>> logs/select_canto.log | tail -1; }
declare -A DIR; DIR[$REL]=$W; C=""
for n in dpo corr; do [ -f runs/4canto_$n/final/model.safetensors ] && { DIR[canto_$n]=runs/4canto_$n/final; C="$C canto_$n"; }; done
[ -n "$C" ] || { say "no trained model; the released Canto-Instruct stays"; say "FAMILY_DONE best=$REL"; exit 0; }
P=""; for n in $C; do evl ${DIR[$n]} $n & P="$P $!"; sleep 5; done; wait $P
B=$(pick $C); say "best of DPO / corrective SFT: $B ($(grep "^$B " logs/select_canto.log | tail -1 | cut -c1-230))"
if before 22:35:00; then
  $PY code/interp.py $W ${DIR[$B]} runs/4canto_half 0.5 > logs/interp_canto.log 2>&1; DIR[canto_half_a50]=runs/4canto_half_a50
  evl runs/4canto_half_a50 canto_half_a50; B=$(pick $C canto_half_a50); say "best after interpolation: $B"
fi
ev ${DIR[$B]} $B
B=$($PY code/select_best.py $B $REL 2>> logs/select_canto.log | tail -1)
say "final best including the released model: $B ($(grep "^$B " logs/select_canto.log | tail -1 | cut -c1-240))"
mkdir -p best/canto && rsync -a ${DIR[$B]}/ best/canto/ && echo "$B ${DIR[$B]}" > best/canto/WHICH.txt
{ $PY code/summarize_evals.py canto_base $REL $C $( [ -n "${DIR[canto_half_a50]}" ] && echo canto_half_a50 ); echo; echo "best: $B (${DIR[$B]})"; } > evals/TABLE_canto_final.md 2>&1
say "FAMILY_DONE best=$B"
