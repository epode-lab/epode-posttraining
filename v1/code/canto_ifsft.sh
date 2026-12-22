#!/bin/bash
# canto_ifsft.sh (B300): a third Canto candidate. Low-learning-rate supervised step from the released Canto-Instruct on the
# 21.7K teacher answers that pass the IFEval checkers + the corrective set (teacher conversations of Canto's own flagged
# prompts) + replay of Canto-style teacher rows. Light evaluation; when the Canto pipeline has picked its best, the better of
# the two (and the released model) gets the full evaluation and best/canto is updated.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) [canto ifsft] $*" >> $L; }
before(){ [ $(date +%s) -lt $(date -u -d "2026-12-19 $1" +%s) ]; }
W=weights/Canto-3.3B-Instruct; REL=canto_instruct_released; D=data/teacher_canto
$PY code/render_rows.py $W/tokenizer.json data/ifsft_rows.jsonl $D/ifsft_one.jsonl 2048 > logs/canto_ifsft_render.log 2>&1
cat $D/ifsft_one.jsonl $D/corr_train.jsonl > $D/ifsft_train.jsonl; shuf -n 8000 --random-source=<(yes 9) $D/all_train.jsonl >> $D/ifsft_train.jsonl
python3 - <<'P'
import json; R = "/opt/posttrain_v1"
json.dump(dict(experiment="canto-ifsft", model_dir=f"{R}/weights/Canto-3.3B-Instruct", train=f"{R}/data/teacher_canto/ifsft_train.jsonl",
               dev=f"{R}/data/teacher_canto/dev.jsonl", out=f"{R}/runs/4canto_ifsft", lr=3e-6, weight_decay=0.0, epochs=1, micro_tokens=8000,
               grad_accum=2, warmup_ratio=0.03, min_lr_ratio=0.1, eval_every=300, save_every=0, router_lr_mult=0.1, init_special=False,
               compile=True, pad_id=100257, log_every=20), open("configs/canto_ifsft.json", "w"), indent=1)
P
for try in 1 2 3 4 5; do $PY code/sft_train.py configs/canto_ifsft.json > runs/4canto_ifsft.log 2>&1 && break; sleep 60; done
[ -f runs/4canto_ifsft/final/model.safetensors ] || { say "no model"; exit 0; }
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
EVAL_LIGHT=1 ev runs/4canto_ifsft/final canto_ifsft
say "light eval: $($PY code/select_best.py canto_ifsft --ref $REL 2>&1 | grep -E "^(canto_ifsft|$REL) " | cut -c1-230 | tr '\n' ';')"
for i in $(seq 1 120); do grep -q "\[canto\] FAMILY_DONE" $L && break; sleep 15; done
before 22:55:00 || { say "no time for the full evaluation"; exit 0; }
ev runs/4canto_ifsft/final canto_ifsft
read CUR CDIR < best/canto/WHICH.txt 2>/dev/null || CUR=$REL
B=$($PY code/select_best.py canto_ifsft $CUR $REL 2>> logs/select_canto.log | tail -1)
say "final pick among canto_ifsft, $CUR, released: $B ($(grep "^$B " logs/select_canto.log | tail -1 | cut -c1-240))"
if [ "$B" = canto_ifsft ]; then rsync -a runs/4canto_ifsft/final/ best/canto/ && echo "canto_ifsft runs/4canto_ifsft/final" > best/canto/WHICH.txt; fi
{ $PY code/summarize_evals.py canto_base $REL canto_corr canto_dpo canto_half_a50 canto_ifsft; echo; echo "best: $B"; } > evals/TABLE_canto_final.md 2>&1
say "CANTO_IFSFT_DONE best=$B"
