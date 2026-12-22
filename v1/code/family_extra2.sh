#!/bin/bash
# family_extra2.sh note|verse (B300): continues family_extra.sh from the end of the supervised instruction-following step.
# Changes: no second IF sampling (IF pairs in DPO did not move IFEval in round 1); the DPO-2 replay is the supervised step's
# own training file (verified IF answers + math RFT + mix replay), so fixing stop / loop does not wash out what was just learned.
#   supervised model -> light eval -> on-policy answers on 6,000 open-ended prompts -> stop / loop / long pairs -> DPO 2 (2 epochs)
#   -> light eval -> interpolation 0.85 with the base -> full evaluation -> final pick -> best/<family> + table
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; F=$1; say(){ echo "$(date -u +%FT%TZ) [$F extra] $*" >> $L; }
before(){ [ $(date +%s) -lt $(date -u -d "2026-12-19 $1" +%s) ]; }
if [ $F = note ]; then BASE=weights/Note-0.5B-Base; REL=note_instruct_released; MIX=data/mix_note_v1_50m; LR=5e-6; NOP=6000; R1=note_sft_B_lr5e5; R1D=runs/010_sft50m_B_lr5e5/final
else BASE=weights/Verse-1B-Base; REL=verse_instruct_released; MIX=data/mix_verse_v1; LR=4e-6; NOP=6000; R1=verse_sft_B_lr3e5; R1D=runs/020_verse_sft_B_lr3e5/final; fi
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
evl(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; EVAL_LIGHT=1 bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
pick(){ $PY code/select_best.py "$@" --ref $REL 2>> logs/select_${F}_extra.log | tail -1; }
P0=${F}_dpo; D0=runs/2${F}_dpo/final; PREV=$P0; PDIR=$D0
while pgrep -f "code/sft_train.py configs/${F}_ifsft.json" > /dev/null; do sleep 10; done
if [ ! -f runs/5${F}_ifsft/final/model.safetensors ]; then      # the first attempt may have died: run it again here
  for try in 1 2 3 4; do $PY code/sft_train.py configs/${F}_ifsft.json > runs/5${F}_ifsft.log 2>&1 && break; sleep 60; done
fi
if [ -f runs/5${F}_ifsft/final/model.safetensors ]; then
  evl runs/5${F}_ifsft/final ${F}_ifsft; B1=$(pick $P0 ${F}_ifsft); say "after the supervised IF + math step: best $B1 ($(grep "^${F}_ifsft " logs/select_${F}_extra.log | tail -1 | cut -c1-230))"
  [ "$B1" = "${F}_ifsft" ] && { PREV=${F}_ifsft; PDIR=runs/5${F}_ifsft/final; }
else say "supervised IF step produced no model"; fi
REPLAY=$MIX/train.jsonl; [ "$PREV" = "${F}_ifsft" ] && REPLAY=data/ifsft_${F}_train.jsonl
if before 22:25:00; then
  grep -v -E '"domain": "math"' $MIX/rows_train.jsonl | shuf -n $NOP --random-source=<(yes 2) > data/onpolicy2_${F}_rows.jsonl
  $PY code/onpolicy_gen.py $PDIR data/onpolicy2_${F}_rows.jsonl data/onpolicy2_${F}.jsonl > logs/onpolicy2_$F.log 2>&1; say "on-policy 2 ($PREV): $(tail -1 logs/onpolicy2_$F.log)"
  $PY code/build_pairs.py data/onpolicy2_${F}.jsonl data/pairs2_${F}.jsonl 3000 > logs/pairs2_$F.log 2>&1; say "pairs 2: $(tail -1 logs/pairs2_$F.log | cut -c1-200)"
  python3 -c "import json; json.dump(dict(model_dir='/opt/posttrain_v1/$PDIR', pairs='/opt/posttrain_v1/data/pairs2_${F}.jsonl', replay='/opt/posttrain_v1/$REPLAY', out='/opt/posttrain_v1/runs/5${F}_dpo2', lr=$LR, beta=0.1, sft_weight=0.05, replay_weight=0.5, micro_bs=4, grad_accum=8, epochs=2), open('configs/${F}_dpo2.json','w'), indent=1)"
  for try in 1 2 3 4 5; do $PY code/dpo_train.py configs/${F}_dpo2.json > runs/5${F}_dpo2.log 2>&1 && break; sleep 60; done
fi
C="$PREV $R1"
if [ -f runs/5${F}_dpo2/final/model.safetensors ]; then
  evl runs/5${F}_dpo2/final ${F}_dpo2; say "DPO 2 light eval: $($PY code/select_best.py ${F}_dpo2 $PREV --ref $REL 2>&1 | grep "^${F}_dpo2 " | cut -c1-220)"
  if before 22:52:00; then
    $PY code/interp.py $BASE runs/5${F}_dpo2/final runs/5${F}_dpo2i 0.85 > logs/interp2_$F.log 2>&1
    ev runs/5${F}_dpo2/final ${F}_dpo2 & P1=$!; ev runs/5${F}_dpo2i_a85 ${F}_dpo2_a85 & P2=$!; [ "$PREV" != "$P0" ] && { ev $PDIR $PREV & P3=$!; }; wait $P1 $P2 $P3
    C="$C ${F}_dpo2 ${F}_dpo2_a85"
  else C="$C ${F}_dpo2"; fi
else say "no DPO 2 model"; [ "$PREV" != "$P0" ] && before 23:00:00 && ev $PDIR $PREV; fi
B=$(pick $C); say "final pick among [$C]: $B ($(grep "^$B " logs/select_${F}_extra.log | tail -1 | cut -c1-260))"
case $B in ${F}_dpo2) D=runs/5${F}_dpo2/final;; ${F}_dpo2_a85) D=runs/5${F}_dpo2i_a85;; ${F}_ifsft) D=runs/5${F}_ifsft/final;; $R1) D=$R1D;; *) D=$D0;; esac
rsync -a $D/ best/$F/ && echo "$B $D" > best/$F/WHICH.txt
{ $PY code/summarize_evals.py ${F}_base $REL $(ls evals | grep -o "^chat_${F}_[A-Za-z0-9_]*\.json$" | sed 's/^chat_//; s/\.json$//' | grep -v -E "^${F}_base$|^$REL$|_002$|_rft$" | sort -u); echo; echo "best: $B ($D)"; } > evals/TABLE_${F}_final.md 2>&1
say "EXTRA_DONE best=$B"
