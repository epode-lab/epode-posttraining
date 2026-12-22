#!/bin/bash
# phaseB.sh note|verse|canto (H100 NVL, 2026-12-20): expert iteration from the RELEASED Instruct model.
#   1. the released model is evaluated here (the gate: every metric is compared with this re-measurement)
#   2. it samples: 6,000 new constraint prompts x 4 (IFEval checkers), 2,500 maths rows x 6 (gold answers), 3,000 open prompts greedy
#   3. self_rft.py keeps only its own passing / correct / clean answers; SFT on them at a low learning rate (1 epoch)
#   4. light evaluation of the result (chat_eval + avg8 + IFEval); the full evaluation follows only for a candidate that holds every
#      light metric against the released model
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=$1; R=${2:-}; ROUND=${3:-8}; L=pipeline.log; say(){ echo "$(date -u +%FT%TZ) [phaseB $F r$ROUND] $*" >> $L; }
case $F in
  note)  W=weights/Note-0.5B-Instruct;  LR=5e-6; MT=16000; GA=1; PAD="";;
  verse) W=weights/Verse-1B-Instruct;   LR=4e-6; MT=16000; GA=1; PAD="";;
  canto) W=weights/Canto-3.3B-Instruct; LR=2e-6; MT=4000;  GA=4; PAD='"pad_id": 100257,';;
esac
LR=${LR_OVERRIDE:-$LR}                                    # 12-20: the sweep found 2x the first learning rate better (Note)
SRC=${R:-$W}; REL=${F}_instruct_released; ROWS=data/mix_note_v1_50m/rows_train.jsonl; D=data/b${ROUND}_$F; mkdir -p $D
# 12-20 speed-up: VLLM=1 samples through a vLLM server of SRC (serve_small.sh + vrun.py; same sampling rule, same checks; parity
# checked on Note: pass rate 57.7 vs 57.9 %, stop 92.3 vs 92.4 %), and the larger sample counts below become affordable.
NIF=${NIF:-6000}; KIF=${KIF:-4}; NMATH=${NMATH:-2500}; KMATH=${KMATH:-6}; NOPEN=${NOPEN:-3000}
case $F in note) PORT=8411;; verse) PORT=8412;; canto) PORT=8413;; esac
if [ "${VLLM:-0}" = 1 ]; then SAMPLER="$PY code/vrun.py"; export VGEN_URL=http://127.0.0.1:$PORT/v1/completions; else SAMPLER=$PY; fi
ev(){ d=$1; n=$2; light=${3:-1}; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; EVAL_LIGHT=$light bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
say "start from $SRC"
[ "${VLLM:-0}" = 1 ] || { [ -s evals/chat_$REL.json ] && [ -d evals/$REL ] || { ev $W $REL 0 & P0=$!; }; }
[ -s $D/if_prompts.jsonl ] || shuf -n $NIF --random-source=<(yes $ROUND) data/ifb_prompts.jsonl > $D/if_prompts.jsonl
[ -s $D/math_rows.jsonl ] || grep '"domain": "math"' $ROWS | grep '"answer"' | shuf -n $NMATH --random-source=<(yes $ROUND) > $D/math_rows.jsonl
[ -s $D/open_rows.jsonl ] || grep -v '"domain": "math"' $ROWS | shuf -n $NOPEN --random-source=<(yes $ROUND) > $D/open_rows.jsonl
if [ "${VLLM:-0}" = 1 ]; then for t in 1 2 3; do UTIL=${UTIL:-0.2} bash code/serve_small.sh start /opt/posttrain_v1/$SRC $PORT ${KVGB:-10} 512 && break; sleep 60; done; fi
[ -s $D/if_samples.jsonl ] || $SAMPLER code/if_round.py sample $SRC $D/if_prompts.jsonl $D/if_samples.jsonl $KIF > logs/b${ROUND}_${F}_if.log 2>&1
say "IF samples: $(tail -1 logs/b${ROUND}_${F}_if.log)"
[ -s $D/math_samples.jsonl ] || $SAMPLER code/onpolicy_gen.py $SRC $D/math_rows.jsonl $D/math_samples.jsonl --samples $KMATH --temperature 0.8 > logs/b${ROUND}_${F}_math.log 2>&1
$PY code/build_rft.py $D/math_samples.jsonl $D/math_rft.jsonl > logs/b${ROUND}_${F}_rft.log 2>&1; say "maths: $(tail -1 logs/b${ROUND}_${F}_rft.log)"
[ -s $D/open_samples.jsonl ] || $SAMPLER code/onpolicy_gen.py $SRC $D/open_rows.jsonl $D/open_samples.jsonl > logs/b${ROUND}_${F}_open.log 2>&1
if [ "${VLLM:-0}" = 1 ]; then bash code/serve_small.sh stop $PORT; [ -s evals/chat_$REL.json ] && [ -d evals/$REL ] || { ev $W $REL 0 & P0=$!; }; fi
$PY code/self_rft.py $D/if_samples.jsonl $D/math_rft.jsonl $D/open_samples.jsonl $D/rows.jsonl ${OPEN_CAP:-3000} > logs/b${ROUND}_${F}_rows.log 2>&1; say "rows: $(tail -1 logs/b${ROUND}_${F}_rows.log)"
$PY code/render_rows.py $W/tokenizer.json $D/rows.jsonl $D/train.jsonl 2048 > logs/b${ROUND}_${F}_render.log 2>&1
head -n 300 $D/train.jsonl > $D/dev.jsonl
OUT=runs/${ROUND}${F}_rft
cat > configs/${F}_b${ROUND}.json <<J
{"experiment": "${F}-b${ROUND}-selfrft", "model_dir": "/opt/posttrain_v1/$SRC", "train": "/opt/posttrain_v1/$D/train.jsonl", "dev": "/opt/posttrain_v1/$D/dev.jsonl",
 "out": "/opt/posttrain_v1/$OUT", "lr": $LR, "weight_decay": 0.0, "epochs": 1, "micro_tokens": $MT, "grad_accum": $GA, "warmup_ratio": 0.03,
 "min_lr_ratio": 0.1, "eval_every": 200, "save_every": 0, "router_lr_mult": 0.1, "init_special": false, "compile": true, $PAD "log_every": 20}
J
for t in 1 2 3 4 5; do [ -f $OUT/final/model.safetensors ] && break; bash code/trainlock.sh ${NEED_GB:-50} env SFT_MOE_GROUPED=1 $PY code/sft_train.py configs/${F}_b${ROUND}.json > logs/b${ROUND}_${F}_sft.log 2>&1; sleep 30; done
[ -f $OUT/final/model.safetensors ] || { say "SFT failed"; exit 1; }
say "SFT done: $(grep -c '"event": "done"' $OUT/log.jsonl 2>/dev/null) done event"
ev $OUT/final ${F}_b${ROUND} 1
wait $P0 2>/dev/null
$PY code/summarize_evals.py $REL ${F}_b${ROUND} > evals/TABLE_b${ROUND}_$F.md 2>&1
say "light eval: $(tail -1 evals/TABLE_b${ROUND}_$F.md | cut -c1-200)"
say "PHASEB_DONE"
