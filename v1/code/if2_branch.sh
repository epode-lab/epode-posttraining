#!/bin/bash
# if2_branch.sh note|verse (B300): a parallel branch for instruction following, the only step that moved IFEval tonight
# (supervised training on teacher answers that pass the IFEval checkers: Note +5, Verse +7).
#   ifsft2 : from the supervised model, the verified IF answers three more times at twice the learning rate + math RFT + replay
#   merge  : 0.5 / 0.5 weight average of ifsft2 and the DPO-2 model (both start from the same supervised model)
#   final  : the better of them replaces best/<family> only if it beats the main line's pick (full evaluation of the winner)
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; F=$1; say(){ echo "$(date -u +%FT%TZ) [$F if2] $*" >> $L; }
before(){ [ $(date +%s) -lt $(date -u -d "2026-12-19 $1" +%s) ]; }
if [ $F = note ]; then BASE=weights/Note-0.5B-Base; REL=note_instruct_released; MIX=data/mix_note_v1_50m; LR=2e-5
else BASE=weights/Verse-1B-Base; REL=verse_instruct_released; MIX=data/mix_verse_v1; LR=1.5e-5; fi
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
evl(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; EVAL_LIGHT=1 bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
pick(){ $PY code/select_best.py "$@" --ref $REL 2>> logs/select_${F}_if2.log | tail -1; }
M=runs/5${F}_ifsft/final; [ -f $M/model.safetensors ] || { say "no supervised model"; exit 1; }
n=$(wc -l < data/ifsft_${F}_one.jsonl)
cat data/ifsft_${F}_one.jsonl data/ifsft_${F}_one.jsonl data/ifsft_${F}_one.jsonl > data/ifsft2_${F}_train.jsonl
[ -s data/rft_${F}_one.jsonl ] && cat data/rft_${F}_one.jsonl >> data/ifsft2_${F}_train.jsonl
shuf -n $n --random-source=<(yes 11) $MIX/train.jsonl >> data/ifsft2_${F}_train.jsonl
python3 -c "import json; json.dump(dict(experiment='${F}-ifsft2', model_dir='/opt/posttrain_v1/$M', train='/opt/posttrain_v1/data/ifsft2_${F}_train.jsonl', dev='/opt/posttrain_v1/$MIX/dev.jsonl', out='/opt/posttrain_v1/runs/6${F}_ifsft2', lr=$LR, weight_decay=0.0, epochs=1, micro_tokens=16000, grad_accum=1, warmup_ratio=0.03, min_lr_ratio=0.1, eval_every=400, save_every=0, router_lr_mult=0.1, init_special=False, compile=True, log_every=20), open('configs/${F}_ifsft2.json','w'), indent=1)"
for try in 1 2 3 4 5 6; do $PY code/sft_train.py configs/${F}_ifsft2.json > runs/6${F}_ifsft2.log 2>&1 && break; sleep 60; done
[ -f runs/6${F}_ifsft2/final/model.safetensors ] || { say "ifsft2 produced no model"; exit 0; }
evl runs/6${F}_ifsft2/final ${F}_ifsft2; say "ifsft2 light eval: $($PY code/select_best.py ${F}_ifsft2 ${F}_ifsft --ref $REL 2>&1 | grep "^${F}_ifsft2 " | cut -c1-230)"
C="${F}_ifsft2"
for i in $(seq 1 200); do [ -f runs/5${F}_dpo2/final/model.safetensors ] && break; before 22:40:00 || break; sleep 15; done
if [ -f runs/5${F}_dpo2/final/model.safetensors ] && before 22:48:00; then
  $PY code/interp.py runs/5${F}_dpo2/final runs/6${F}_ifsft2/final runs/6${F}_merge 0.5 > logs/merge_$F.log 2>&1
  evl runs/6${F}_merge_a50 ${F}_merge; say "merge light eval: $($PY code/select_best.py ${F}_merge ${F}_ifsft --ref $REL 2>&1 | grep "^${F}_merge " | cut -c1-230)"; C="$C ${F}_merge"
fi
for i in $(seq 1 200); do grep -q "\[$F extra\] EXTRA_DONE" $L && break; before 22:56:00 || break; sleep 15; done
read CUR CDIR < best/$F/WHICH.txt
W=$(pick $C $CUR); say "light comparison among [$C $CUR]: $W"
if [ "$W" != "$CUR" ] && before 23:02:00; then
  case $W in ${F}_ifsft2) D=runs/6${F}_ifsft2/final;; ${F}_merge) D=runs/6${F}_merge_a50;; esac
  ev $D $W; B=$(pick $W $CUR); say "full comparison: $B ($(grep "^$B " logs/select_${F}_if2.log | tail -1 | cut -c1-260))"
  if [ "$B" = "$W" ]; then rsync -a $D/ best/$F/ && echo "$W $D" > best/$F/WHICH.txt; fi
  { $PY code/summarize_evals.py ${F}_base $REL $(ls evals | grep -o "^chat_${F}_[A-Za-z0-9_]*\.json$" | sed 's/^chat_//; s/\.json$//' | grep -v -E "^${F}_base$|^$REL$|_002$|_rft$" | sort -u); echo; echo "best: $(cat best/$F/WHICH.txt)"; } > evals/TABLE_${F}_final.md 2>&1
fi
say "IF2_DONE best=$(cut -d' ' -f1 best/$F/WHICH.txt)"
