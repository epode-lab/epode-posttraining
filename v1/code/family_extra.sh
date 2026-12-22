#!/bin/bash
# family_extra.sh note|verse (B300): one more iteration after family_round23.sh, within the extended time budget (stop at 23:30Z).
#   The family's best model answers a fresh sample of training prompts again; what it still gets wrong becomes a second set of
#   preference pairs, joined by the instruction-following pairs of if_stage.sh (IFEval-checker reward); DPO round 2 (with replay) -> light evaluation -> interpolation 0.85 with the base -> full evaluation of
#   both -> the best of (previous best, DPO2, DPO2 interpolated) replaces best/<family> only if it scores higher.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; F=$1; say(){ echo "$(date -u +%FT%TZ) [$F extra] $*" >> $L; }
before(){ [ $(date +%s) -lt $(date -u -d "2026-12-19 $1" +%s) ]; }
if [ $F = note ]; then BASE=weights/Note-0.5B-Base; REL=note_instruct_released; MIX=data/mix_note_v1_50m; LR=5e-6; NOP=6000; IFLR=1e-5
else BASE=weights/Verse-1B-Base; REL=verse_instruct_released; MIX=data/mix_verse_v1; LR=4e-6; NOP=6000; IFLR=8e-6; fi
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
evl(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; EVAL_LIGHT=1 bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
pick(){ $PY code/select_best.py "$@" --ref $REL 2>> logs/select_${F}_extra.log | tail -1; }
until grep -q "\[$F\] FAMILY_DONE" $L; do sleep 30; done
before 22:20:00 || { say "skipped (time)"; exit 0; }
read PREV PDIR < best/$F/WHICH.txt; say "starting from $PREV ($PDIR)"; P0=$PREV; D0=$PDIR
# ---- supervised instruction-following step: teacher answers that pass the IFEval checkers (if_boost_data.sh), twice, + replay
for i in $(seq 1 120); do grep -q "IFSFT_DATA_READY" $L && break; sleep 10; done
if [ -s data/ifsft_rows.jsonl ]; then
  $PY code/render_rows.py $BASE/tokenizer.json data/ifsft_rows.jsonl data/ifsft_${F}_one.jsonl 2048 > logs/ifsft_render_$F.log 2>&1
  n=$(wc -l < data/ifsft_${F}_one.jsonl); cat data/ifsft_${F}_one.jsonl data/ifsft_${F}_one.jsonl > data/ifsft_${F}_train.jsonl
  for i in $(seq 1 30); do grep -q "\[$F rft\] RFT_DATA_READY" $L && break; sleep 10; done      # math RFT rows (rft_data.sh) join the same step
  if [ -s data/rft_${F}_text.jsonl ]; then
    $PY code/render_rows.py $BASE/tokenizer.json data/rft_${F}_text.jsonl data/rft_${F}_one.jsonl 2048 >> logs/ifsft_render_$F.log 2>&1
    cat data/rft_${F}_one.jsonl >> data/ifsft_${F}_train.jsonl; n=$((n + $(wc -l < data/rft_${F}_one.jsonl) / 2)); say "+ $(wc -l < data/rft_${F}_one.jsonl) math RFT rows"
  fi
  shuf -n $((2 * n)) --random-source=<(yes 7) $MIX/train.jsonl >> data/ifsft_${F}_train.jsonl
  python3 -c "import json; json.dump(dict(experiment='${F}-ifsft', model_dir='/opt/posttrain_v1/$PDIR', train='/opt/posttrain_v1/data/ifsft_${F}_train.jsonl', dev='/opt/posttrain_v1/$MIX/dev.jsonl', out='/opt/posttrain_v1/runs/5${F}_ifsft', lr=$IFLR, weight_decay=0.0, epochs=1, micro_tokens=16000, grad_accum=1, warmup_ratio=0.03, min_lr_ratio=0.1, eval_every=200, save_every=0, router_lr_mult=0.1, init_special=False, compile=True, log_every=20), open('configs/${F}_ifsft.json','w'), indent=1)"
  for try in 1 2 3 4 5; do $PY code/sft_train.py configs/${F}_ifsft.json > runs/5${F}_ifsft.log 2>&1 && break; sleep 60; done
  if [ -f runs/5${F}_ifsft/final/model.safetensors ]; then
    evl runs/5${F}_ifsft/final ${F}_ifsft; B1=$(pick $PREV ${F}_ifsft); say "after supervised IF step ($n verified rows x2 + replay): best $B1 ($(grep "^${F}_ifsft " logs/select_${F}_extra.log | tail -1 | cut -c1-230))"
    [ "$B1" = "${F}_ifsft" ] && { PREV=${F}_ifsft; PDIR=runs/5${F}_ifsft/final; }
  else say "supervised IF step produced no model"; fi
fi
# open-ended prompts only (no math): this is where not stopping and looping come from; math is handled by the RFT round
grep -v -E '"domain": "math"' $MIX/rows_train.jsonl | shuf -n $NOP --random-source=<(yes 2) > data/onpolicy2_${F}_rows.jsonl
$PY code/onpolicy_gen.py $PDIR data/onpolicy2_${F}_rows.jsonl data/onpolicy2_${F}.jsonl > logs/onpolicy2_$F.log 2>&1; say "on-policy 2: $(tail -1 logs/onpolicy2_$F.log)"
$PY code/build_pairs.py data/onpolicy2_${F}.jsonl data/pairs2_${F}.jsonl 3000 > logs/pairs2_$F.log 2>&1; say "pairs 2: $(tail -1 logs/pairs2_$F.log | cut -c1-260)"
# second instruction-following iteration: the current best model answers the constraint prompts again (IFEval-checker reward)
$PY code/if_round.py sample $PDIR data/if_prompts.jsonl data/if2_${F}_samples.jsonl 3 > logs/if2_sample_$F.log 2>&1; say "IF samples 2: $(tail -1 logs/if2_sample_$F.log)"
$PY code/if_round.py pairs data/if2_${F}_samples.jsonl data/if2_${F}_pairs.jsonl data/if_teacher_out.jsonl > logs/if2_pairs_$F.log 2>&1
if [ -s data/if2_${F}_pairs.jsonl ]; then cat data/if2_${F}_pairs.jsonl >> data/pairs2_${F}.jsonl; shuf --random-source=<(yes 3) data/pairs2_${F}.jsonl -o data/pairs2_${F}.jsonl; say "added $(wc -l < data/if2_${F}_pairs.jsonl) instruction-following pairs, total $(wc -l < data/pairs2_${F}.jsonl)"; fi
python3 -c "import json; json.dump(dict(model_dir='/opt/posttrain_v1/$PDIR', pairs='/opt/posttrain_v1/data/pairs2_${F}.jsonl', replay='/opt/posttrain_v1/$MIX/train.jsonl', out='/opt/posttrain_v1/runs/5${F}_dpo2', lr=$LR, beta=0.1, sft_weight=0.05, replay_weight=0.5, micro_bs=4, grad_accum=8, epochs=2), open('configs/${F}_dpo2.json','w'), indent=1)"
for try in 1 2 3 4 5; do $PY code/dpo_train.py configs/${F}_dpo2.json > runs/5${F}_dpo2.log 2>&1 && break; sleep 60; done
if [ -f runs/5${F}_dpo2/final/model.safetensors ]; then
  evl runs/5${F}_dpo2/final ${F}_dpo2
  if before 22:50:00; then
    $PY code/interp.py $BASE runs/5${F}_dpo2/final runs/5${F}_dpo2i 0.85 > logs/interp2_$F.log 2>&1
    ev runs/5${F}_dpo2/final ${F}_dpo2 & P1=$!; ev runs/5${F}_dpo2i_a85 ${F}_dpo2_a85 & P2=$!; wait $P1 $P2
    [ "$PREV" != "$P0" ] && ev $PDIR $PREV                 # the supervised IF model also gets the full evaluation
    B=$(pick $P0 $PREV ${F}_dpo2 ${F}_dpo2_a85)
  else B=$(pick $P0 $PREV ${F}_dpo2); fi
else
  say "DPO 2 produced no model"; [ "$PREV" != "$P0" ] && before 23:00:00 && ev $PDIR $PREV; B=$(pick $P0 $PREV)
fi
say "best after the extra round: $B ($(grep "^$B " logs/select_${F}_extra.log | tail -1 | cut -c1-240))"
case $B in ${F}_dpo2) D=runs/5${F}_dpo2/final;; ${F}_dpo2_a85) D=runs/5${F}_dpo2i_a85;; ${F}_ifsft) D=runs/5${F}_ifsft/final;; *) D=$D0;; esac
if [ "$B" != "$P0" ]; then rsync -a $D/ best/$F/ && echo "$B $D" > best/$F/WHICH.txt; fi
if curl -s localhost:8100/v1/models | grep -q teacher; then
  /opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_$B.samples.jsonl evals/chat_$REL.samples.jsonl evals/judge_final_${F}.json --url http://127.0.0.1:8100/v1 > /dev/null 2>&1
fi
{ $PY code/summarize_evals.py ${F}_base $REL $(ls evals | grep -o "^chat_${F}_[A-Za-z0-9_]*\.json$" | sed 's/^chat_//; s/\.json$//' | grep -v -E "^${F}_base$|^$REL$" | sort -u)
  echo; echo "best: $B ($D)"; [ -f evals/judge_final_${F}.json ] && echo "judge, best vs released: $(python3 -c "import json;d=json.load(open('evals/judge_final_${F}.json'));print({k:d[k] for k in ('all','en','zh') if k in d})")"; } > evals/TABLE_${F}_final.md 2>&1
say "EXTRA_DONE best=$B"
