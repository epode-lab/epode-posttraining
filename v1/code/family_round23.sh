#!/bin/bash
# family_round23.sh note|verse (B300): automatic rounds 2 and 3 for one model family, after its round-1 evaluations.
#   R2   on-policy error mining with the best SFT model -> preference pairs -> DPO with replay
#   R3   math rejection-sampling fine-tuning: the model's own correct, shortest sampled solutions (+ replay)
#   end  weight interpolation (0.85) of the tuned model with the base to keep knowledge; full evaluation; final pick
# Intermediate candidates get the light evaluation (chat, avg8, IFEval); MMLU and the Chinese tests go to the finalists.
# Every candidate gets the full evaluation; select_best.py picks by the composite score; the final best is copied to best/<family>.
# Deadline: steps that would start after their cut-off time are skipped (the pod stops at 23:30Z = 23:30 UTC).
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; F=$1; say(){ echo "$(date -u +%FT%TZ) [$F] $*" >> $L; }
before(){ [ $(date +%s) -lt $(date -u -d "2026-12-19 $1" +%s) ]; }
if [ $F = note ]; then
  BASE=weights/Note-0.5B-Base; REL=note_instruct_released; MIX=data/mix_note_v1_50m; GATE="round1: Note evals done"
  declare -A DIR=([note_sft_A_lr3e5]=runs/010_sft50m_A_lr3e5/final [note_sft_B_lr5e5]=runs/010_sft50m_B_lr5e5/final [note_sft_C_lr2e5]=runs/010_sft50m_C_lr2e5/final [note_sft_D_lr3e5_nocode]=runs/010_sft50m_D_lr3e5_nocode/final)
  DPO_LR=3e-6; RFT_LR=8e-6; MT=16000; NOP=8000; NRFT=3000
else
  BASE=weights/Verse-1B-Base; REL=verse_instruct_released; MIX=data/mix_verse_v1; GATE="round1: Verse evals done"
  declare -A DIR=([verse_sft_A_lr2e5]=runs/020_verse_sft_A_lr2e5/final [verse_sft_B_lr3e5]=runs/020_verse_sft_B_lr3e5/final)
  DPO_LR=2e-6; RFT_LR=6e-6; MT=16000; NOP=8000; NRFT=3000
fi
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
pick(){ $PY code/select_best.py "$@" --ref $REL 2>> logs/select_$F.log | tail -1; }
evl(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; EVAL_LIGHT=1 bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
until grep -q "$GATE" $L; do sleep 30; done
CANDS="${!DIR[@]}"; BEST=$(pick $CANDS); say "R1 best SFT: $BEST ($(grep "^$BEST " logs/select_$F.log | tail -1 | cut -c1-220))"; B2=$BEST

# ---- R2b on-policy mining + DPO
if before 22:00:00; then
  shuf -n $NOP --random-source=<(yes) $MIX/rows_train.jsonl > data/onpolicy_${F}_rows.jsonl
  [ -s data/onpolicy_${F}.jsonl ] && grep -q '"rows"' logs/onpolicy_$F.log 2>/dev/null || $PY code/onpolicy_gen.py ${DIR[$B2]} data/onpolicy_${F}_rows.jsonl data/onpolicy_${F}.jsonl > logs/onpolicy_$F.log 2>&1   # reused when the script is restarted
  say "R2b on-policy ($B2): $(tail -1 logs/onpolicy_$F.log)"
  $PY code/build_pairs.py data/onpolicy_${F}.jsonl data/pairs_${F}.jsonl 3000 > logs/pairs_$F.log 2>&1; say "R2b pairs: $(tail -1 logs/pairs_$F.log | cut -c1-300)"
  if [ -s data/if_${F}_pairs.jsonl ]; then      # instruction-following pairs from if_stage.sh (IFEval-checker reward) join the same DPO
    cat data/if_${F}_pairs.jsonl >> data/pairs_${F}.jsonl; shuf --random-source=<(yes 5) data/pairs_${F}.jsonl -o data/pairs_${F}.jsonl; say "R2b + $(wc -l < data/if_${F}_pairs.jsonl) instruction-following pairs = $(wc -l < data/pairs_${F}.jsonl)"
  fi
  python3 -c "import json; json.dump(dict(model_dir='/opt/posttrain_v1/${DIR[$B2]}', pairs='/opt/posttrain_v1/data/pairs_${F}.jsonl', replay='/opt/posttrain_v1/$MIX/train.jsonl', out='/opt/posttrain_v1/runs/2${F}_dpo', lr=$DPO_LR, beta=0.1, sft_weight=0.05, replay_weight=0.5, micro_bs=8, grad_accum=4, epochs=1), open('configs/${F}_dpo.json','w'), indent=1)"
  for try in 1 2 3 4 5; do $PY code/dpo_train.py configs/${F}_dpo.json > runs/2${F}_dpo.log 2>&1 && break; sleep 60; done      # shared GPU: retry after out-of-memory
  if [ -f runs/2${F}_dpo/final/model.safetensors ]; then DIR[${F}_dpo]=runs/2${F}_dpo/final; evl ${DIR[${F}_dpo]} ${F}_dpo; B3=$(pick $B2 ${F}_dpo); else say "R2b DPO produced no model"; B3=$B2; fi
  say "R2b best after DPO: $B3"
else B3=$B2; say "R2b skipped (time)"; fi

# ---- R3 math RFT
if before 22:10:00; then
  grep -E '"domain": "math"' $MIX/rows_train.jsonl | shuf -n $NRFT --random-source=<(yes) > data/rft_${F}_rows.jsonl
  $PY code/onpolicy_gen.py ${DIR[$B3]} data/rft_${F}_rows.jsonl data/rft_${F}_samples.jsonl --samples 4 --temperature 0.8 > logs/rft_gen_$F.log 2>&1
  $PY code/build_rft.py data/rft_${F}_samples.jsonl data/rft_${F}_text.jsonl > logs/rft_build_$F.log 2>&1; say "R3 RFT set: $(tail -1 logs/rft_build_$F.log)"
  $PY code/render_rows.py $BASE/tokenizer.json data/rft_${F}_text.jsonl data/rft_${F}_train.jsonl 2048 > /dev/null 2>&1
  shuf -n $(( 2 * $(wc -l < data/rft_${F}_train.jsonl) )) --random-source=<(yes) $MIX/train.jsonl >> data/rft_${F}_train.jsonl      # replay 2 : 1
  python3 -c "import json; json.dump(dict(experiment='${F}-rft', model_dir='/opt/posttrain_v1/${DIR[$B3]}', train='/opt/posttrain_v1/data/rft_${F}_train.jsonl', dev='/opt/posttrain_v1/$MIX/dev.jsonl', out='/opt/posttrain_v1/runs/3${F}_rft', lr=$RFT_LR, weight_decay=0.0, epochs=1, micro_tokens=$MT, grad_accum=1, warmup_ratio=0.05, min_lr_ratio=0.1, eval_every=100, save_every=0, router_lr_mult=0.1, init_special=False, compile=True, log_every=20), open('configs/${F}_rft.json','w'), indent=1)"
  for try in 1 2 3 4; do $PY code/sft_train.py configs/${F}_rft.json > runs/3${F}_rft.log 2>&1 && break; sleep 60; done
  if [ -f runs/3${F}_rft/final/model.safetensors ]; then DIR[${F}_rft]=runs/3${F}_rft/final; evl ${DIR[${F}_rft]} ${F}_rft; B4=$(pick $B3 ${F}_rft); else say "R3 RFT produced no model"; B4=$B3; fi
  say "R3 best after RFT: $B4"
else B4=$B3; say "R3 skipped (time)"; fi

# ---- final: interpolate the tuned model with the base (keeps knowledge), full evaluation of both, pick with every metric
if before 22:45:00; then
  $PY code/interp.py $BASE ${DIR[$B4]} runs/1${F}_final 0.85 > logs/interp_$F.log 2>&1; DIR[${F}_final_a85]=runs/1${F}_final_a85
  ev ${DIR[$B4]} $B4 & P1=$!; ev ${DIR[${F}_final_a85]} ${F}_final_a85 & P2=$!; wait $P1 $P2
  B5=$(pick $B4 ${F}_final_a85 $BEST); say "final pick with full metrics: $B5 ($(grep "^$B5 " logs/select_$F.log | tail -1 | cut -c1-240))"; B4=$B5
else say "final interpolation skipped (time)"; fi
mkdir -p best/$F && rsync -a ${DIR[$B4]}/ best/$F/ && echo "$B4 ${DIR[$B4]}" > best/$F/WHICH.txt
if curl -s localhost:8100/v1/models | grep -q teacher; then
  /opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_$B4.samples.jsonl evals/chat_$REL.samples.jsonl evals/judge_final_${F}.json --url http://127.0.0.1:8100/v1 > /dev/null 2>&1
fi
{ $PY code/summarize_evals.py ${F}_base $REL $(ls evals | grep -o "^chat_${F}_[A-Za-z0-9_]*\.json$" | sed 's/^chat_//; s/\.json$//' | grep -v -E "^${F}_base$|^$REL$" | sort -u)
  echo; echo "best: $B4 (${DIR[$B4]})"; [ -f evals/judge_final_${F}.json ] && echo "judge, best vs released: $(python3 -c "import json;d=json.load(open('evals/judge_final_${F}.json'));print({k:d[k] for k in ('all','en','zh') if k in d})")"; } > evals/TABLE_${F}_final.md 2>&1
say "FAMILY_DONE best=$B4"
