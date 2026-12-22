#!/bin/bash
# sweep.sh note|verse ROUND (H100, 2026-12-20): variants on the same self-generated data of phaseB round ROUND, each screened with
# fast_eval (vLLM): SFT at 2x and 4x the learning rate, SFT with the instruction-following rows doubled, and on-policy DPO on the
# model's own pass / fail pairs (instruction following + maths) with the self rows as SFT replay. Results: evals/fchat_* / fifeval_*.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=$1; RD=${2:-8}; D=data/b${RD}_$F; L=pipeline.log; say(){ echo "$(date -u +%FT%TZ) [sweep $F r$RD] $*" >> $L; }
case $F in note) W=weights/Note-0.5B-Instruct; LR=5e-6; MT=16000; GA=1; PORT=8415;; verse) W=weights/Verse-1B-Instruct; LR=4e-6; MT=16000; GA=1; PORT=8416;; esac
sft(){ name=$1; lr=$2; train=$3; ep=$4; out=runs/${RD}${F}_$name
  cat > configs/${F}_b${RD}_$name.json <<J
{"experiment": "${F}-b${RD}-$name", "model_dir": "/opt/posttrain_v1/$W", "train": "/opt/posttrain_v1/$train", "dev": "/opt/posttrain_v1/$D/dev.jsonl",
 "out": "/opt/posttrain_v1/$out", "lr": $lr, "weight_decay": 0.0, "epochs": $ep, "micro_tokens": $MT, "grad_accum": $GA, "warmup_ratio": 0.03,
 "min_lr_ratio": 0.1, "eval_every": 200, "save_every": 0, "router_lr_mult": 0.1, "init_special": false, "compile": true, "log_every": 20}
J
  for t in 1 2 3 4 5; do [ -f $out/final/model.safetensors ] && break; bash code/trainlock.sh ${NEED_GB:-50} env SFT_MOE_GROUPED=1 $PY code/sft_train.py configs/${F}_b${RD}_$name.json > logs/b${RD}_${F}_$name.log 2>&1; sleep 30; done
  [ -f $out/final/model.safetensors ] && { [ -s evals/fifeval_${F}_b${RD}_$name.json ] || bash code/fe.sh /opt/posttrain_v1/$out/final ${F}_b${RD}_$name $PORT; } || say "$name training failed"; }
say start
# base round (phaseB output) screened too, and the released model as the reference
[ -s evals/fifeval_${F}_rel.json ] || bash code/fe.sh /opt/posttrain_v1/$W ${F}_rel $PORT
[ -s evals/fifeval_${F}_b${RD}.json ] || bash code/fe.sh /opt/posttrain_v1/runs/${RD}${F}_rft/final ${F}_b${RD} $PORT
sft lr2x $(python3 -c "print($LR*2)") $D/train.jsonl 1
sft lr4x $(python3 -c "print($LR*4)") $D/train.jsonl 1
grep '"selfrft_if"' $D/rows.jsonl > /dev/null; python3 - <<P
import json
rows=[json.loads(l) for l in open("$D/train.jsonl")]
out=open("$D/train_if2x.jsonl","w")
for r in rows:
    out.write(json.dumps(r)+"\n")
    if r.get("src","").endswith("_if") or "selfrft_if" in r.get("src",""): out.write(json.dumps(r)+"\n")
P
sft if2x $(python3 -c "print($LR*2)") $D/train_if2x.jsonl 1
$PY code/self_pairs.py $D/if_samples.jsonl $D/math_samples.jsonl $D/open_samples.jsonl $D/self_pairs.jsonl > logs/b${RD}_${F}_pairs.log 2>&1; say "pairs: $(tail -1 logs/b${RD}_${F}_pairs.log)"
out=runs/${RD}${F}_dpo
cat > configs/${F}_b${RD}_dpo.json <<J
{"model_dir": "/opt/posttrain_v1/$W", "pairs": "/opt/posttrain_v1/$D/self_pairs.jsonl", "replay": "/opt/posttrain_v1/$D/train.jsonl",
 "out": "/opt/posttrain_v1/$out", "lr": 2e-06, "beta": 0.1, "sft_weight": 0.05, "replay_weight": 0.5, "micro_bs": 4, "grad_accum": 8, "epochs": 1}
J
for t in 1 2 3 4 5; do [ -f $out/final/model.safetensors ] && break; bash code/trainlock.sh ${DPO_NEED_GB:-60} $PY code/dpo_train.py configs/${F}_b${RD}_dpo.json > logs/b${RD}_${F}_dpo.log 2>&1; sleep 30; done
[ -f $out/final/model.safetensors ] && bash code/fe.sh /opt/posttrain_v1/$out/final ${F}_b${RD}_dpo $PORT || say "dpo failed"
$PY code/fsum.py ${F}_rel ${F}_b${RD} ${F}_b${RD}_lr2x ${F}_b${RD}_lr4x ${F}_b${RD}_if2x ${F}_b${RD}_dpo > evals/FSWEEP_${F}_b${RD}.md
say "SWEEP_DONE"
