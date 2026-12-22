#!/bin/bash
# canto_stage2.sh (B300): Canto 3.3B, improving the released Canto-Instruct with its own mistakes (after canto_stage1.sh).
#   X1 dpo   preference optimisation on (teacher reply > the model's flagged reply) pairs, with replay of teacher rows
#   X2 corr  corrective SFT at a low learning rate: teacher conversations of the flagged prompts + as many unflagged ones
#   X3 half  weight interpolation (0.5) between Canto-Instruct and the better of X1 / X2: a smaller, safer step
# Full evaluation of each; select_best.py against the released Canto-Instruct; best copied to best/canto; table + judge.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) [canto] $*" >> $L; }
before(){ [ $(date +%s) -lt $(date -u -d "2026-12-19 $1" +%s) ]; }
W=weights/Canto-3.3B-Instruct; REL=canto_instruct_released; D=data/teacher_canto
until grep -q "CANTO_STAGE1_DONE" $L; do sleep 30; done
# the teacher is only needed for judging from here on: restart it small to leave memory for training
RESTART=1 BASE=8100 MPS=1 bash code/teacher_multi.sh 1 0.2 256 > logs/teacher_small.log 2>&1
$PY - <<'P' >> $L 2>&1
import json, random
rnd = random.Random(1220); flagged, ok = [], []
teach = {json.loads(l)["id"]: l for l in open("data/teacher_canto/rows_all.jsonl")}
for l in open("data/teacher_canto/onpolicy_instruct.jsonl"):
    r = json.loads(l); (ok if r["answers"][0]["ok"] else flagged).append(r["id"])
rnd.shuffle(ok); rnd.shuffle(flagged); flagged = flagged[:30000]
sel = flagged + ok[:len(flagged)]; rnd.shuffle(sel)
open("data/teacher_canto/corr_rows.jsonl", "w").writelines(teach[i] for i in sel if i in teach)
print(f"[canto] corrective set: {len(flagged)} flagged + {min(len(ok), len(flagged))} unflagged teacher conversations")
P
$PY code/render_rows.py $W/tokenizer.json $D/corr_rows.jsonl $D/corr_train.jsonl 2048 > logs/render_canto.log 2>&1
$PY code/render_rows.py $W/tokenizer.json $D/rows_all.jsonl $D/all_train.jsonl 2048 >> logs/render_canto.log 2>&1
head -400 $D/all_train.jsonl > $D/dev.jsonl
python3 - <<'P'
import json
R = "/opt/posttrain_v1"
json.dump(dict(model_dir=f"{R}/weights/Canto-3.3B-Instruct", pairs=f"{R}/data/teacher_canto/pairs.jsonl", replay=f"{R}/data/teacher_canto/all_train.jsonl",
               out=f"{R}/runs/4canto_dpo", lr=1e-6, beta=0.1, sft_weight=0.05, replay_weight=0.5, micro_bs=4, grad_accum=8, epochs=1, max_steps=500),
          open("configs/canto_dpo.json", "w"), indent=1)
json.dump(dict(experiment="canto-corr", model_dir=f"{R}/weights/Canto-3.3B-Instruct", train=f"{R}/data/teacher_canto/corr_train.jsonl",
               dev=f"{R}/data/teacher_canto/dev.jsonl", out=f"{R}/runs/4canto_corr", lr=3e-6, weight_decay=0.0, epochs=1, micro_tokens=8000,
               grad_accum=2, warmup_ratio=0.05, min_lr_ratio=0.1, eval_every=100, save_every=0, router_lr_mult=0.1, init_special=False,
               compile=True, pad_id=100257, log_every=20, max_steps=900), open("configs/canto_corr.json", "w"), indent=1)
P
( for try in 1 2 3 4 5; do $PY code/dpo_train.py configs/canto_dpo.json > runs/4canto_dpo.log 2>&1 && break; sleep 75; done ) & T1=$!
( sleep 20; for try in 1 2 3 4 5; do $PY code/sft_train.py configs/canto_corr.json > runs/4canto_corr.log 2>&1 && break; sleep 75; done ) & T2=$!
wait $T1 $T2; say "training ended: dpo $(grep -c '"event": "done"' runs/4canto_dpo/log.jsonl 2>/dev/null) corr $(grep -c '"event": "done"' runs/4canto_corr/log.jsonl 2>/dev/null)"
ev(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
evl(){ d=$1; n=$2; [ -s evals/chat_$n.json ] || $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; EVAL_LIGHT=1 bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
pick(){ $PY code/select_best.py "$@" --ref $REL 2>> logs/select_canto.log | tail -1; }
declare -A DIR; DIR[$REL]=$W; C=""
for n in dpo corr; do [ -f runs/4canto_$n/final/model.safetensors ] && { DIR[canto_$n]=runs/4canto_$n/final; C="$C canto_$n"; }; done
P=""; for n in $C; do evl ${DIR[$n]} $n & P="$P $!"; sleep 5; done; wait $P
B=$REL; [ -n "$C" ] && B=$(pick $C); say "best of X1/X2: $B"
if [ "$B" != "$REL" ] && before 22:35:00; then
  $PY code/interp.py $W ${DIR[$B]} runs/4canto_half 0.5 > logs/interp_canto.log 2>&1; DIR[canto_half_a50]=runs/4canto_half_a50
  evl runs/4canto_half_a50 canto_half_a50; B=$(pick $C canto_half_a50); say "best after interpolation: $B"
fi
[ "$B" != "$REL" ] && ev ${DIR[$B]} $B                                  # full evaluation (MMLU, Chinese) of the winner only
B=$($PY code/select_best.py $B $REL 2>> logs/select_canto.log | tail -1)   # the released model can win
say "final best including the released model: $B ($(grep "^$B " logs/select_canto.log | tail -1 | cut -c1-240))"
mkdir -p best/canto && rsync -a ${DIR[$B]}/ best/canto/ && echo "$B ${DIR[$B]}" > best/canto/WHICH.txt
/opt/vllm-venv/bin/python code/judge_pairwise.py evals/chat_$B.samples.jsonl evals/chat_$REL.samples.jsonl evals/judge_final_canto.json --url http://127.0.0.1:8100/v1 > /dev/null 2>&1
{ $PY code/summarize_evals.py canto_base $REL $C $( [ -n "${DIR[canto_half_a50]}" ] && echo canto_half_a50 )
  echo; echo "best: $B (${DIR[$B]})"; [ -f evals/judge_final_canto.json ] && echo "judge, best vs released: $(python3 -c "import json;d=json.load(open('evals/judge_final_canto.json'));print({k:d[k] for k in ('all','en','zh') if k in d})")"; } > evals/TABLE_canto_final.md 2>&1
say "FAMILY_DONE best=$B"
