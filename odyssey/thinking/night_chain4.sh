#!/bin/bash
# night_chain4.sh (RTX PRO 6000, 2026-12-18 16:50 UTC): replaces night_chain3 from step D on, after r5's LogiQA regression
# (27.04 vs r4 33.49 / base 32.1: 16% looping to the token limit, finished answers no better than the base, copied teacher
# "drafting / output generation" text). Revised r6 = short-CoT repair instead of long-CoT replay:
#   D  wait for the running r5 greedy eval, then r5 maj@8 (server already up)
#   F  r5 self-sampling (shortest correct of 4, as before; server restarted so serve_floor.env gives 1,024 sequences)
#      prep_r6.py: r5 rows without loops + teacher rows cut before their drafting text and <= 1,000 (logic) / 1,200 (maths)
#      tokens + the base's own verified code rows (replay); build_ds with 10% chat; r6 trained from r5, lr 5e-6, 1 epoch
#   G  r6 eval (greedy + maj@8), teacher judge of r5 and r6, NIGHT_RESULTS summary
#   E  teacher generation resumes (tg_override.json: 352 sequences, max 3,000 tokens, maths last), then GPU_BUSY cleared
L=/opt/teacher/night.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
PY=/opt/omni-tide-20261102/.venv/bin/python; T=/opt/teacher; K=/opt/think
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu_free(){ until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 5000 ]; do sleep 15; done; }
stop_teacher(){
  for p in $(pgrep -f "teacher_gen_v2.py problems_full.jsonl"); do c=$(ps -o args= -p $p); case "$c" in *teacher_gen_v2.py*) kill $p;; esac; done
  sleep 5; p=$(cat $T/serve.pid 2>/dev/null); c=$(ps -o args= -p "$p" 2>/dev/null)
  case "$c" in *vllm*serve*) kill $p; while kill -0 $p 2>/dev/null; do sleep 3; done;; esac; }
start_teacher(){ VLLM_CACHE_ROOT=/opt/cache/vllm HF_HUB_OFFLINE=1 bash $T/serve_teacher.sh; }
train(){ # name ckpt data lr epochs
  gpu_free; cd $K
  $PY train_think.py --ckpt $2 --data $3 --out runs/$1 --lr $4 --emb-lr 5e-6 --think-lr 5e-6 --epochs $5 --warmup 10 \
    --step-tok 131072 --micro-tok 8192 --save 100000 > runs/$1.out 2>&1; say "$1 training rc=$?: $(grep -h ckpt_plan runs/$1/log.jsonl | cut -c1-120) $(grep '"step"' runs/$1/log.jsonl | tail -1 | cut -c1-160)"; }
maj8(){ cd $K; EV_TAGS=text EV_K=8 $PY eval_think.py evals/$1_think_maj8.json think gsm8k,math500,logiqa_en,mmlu,csqa > evals/$1_think_maj8.log 2>&1; say "$1 maj@8: $(grep EVAL evals/$1_think_maj8.log | cut -c12-90 | tr '\n' ';')"; }
judge(){ cd $K; $PY judge_think.py evals/$1_think.json gsm8k,math500,logiqa_en > evals/$1_judge.log 2>&1; say "$1 judge: $(grep JUDGE evals/$1_judge.log | tr '\n' ';' | cut -c1-400)"; }
say "night chain v4 starts (revised r6); GPU_BUSY stays set"; touch $K/GPU_BUSY
# ---- D (rest)
while pgrep -f "eval_think.py evals/r5_think.json think" > /dev/null; do sleep 20; done
say "r5 greedy: $(grep EVAL $K/evals/r5_think.log | cut -c12-75 | tr '\n' ';')"
maj8 r5
# ---- F
R5=$(ls -t $K/runs/r5/step_*.pt | head -1)
/opt/epode_vllm/serve.sh stop; gpu_free
if EV_SEQS=512 /opt/epode_vllm/serve.sh start $R5; then
  cd $K; rm -f data/rft_r5.jsonl; t0=$(date +%s)
  DS_THINK=1 DS_TAGS=text DS_SHORTEST=1 DS_KEEP=1 DS_LIMIT=16000 DS_SKIP=ds_csqa,ds_mbpp,ds_synth_fn \
    $PY /opt/think/distill_v4.py data/rft_r5.jsonl > data/rft_r5.log 2>&1; say "F: r5 self-sampling rc=$? in $(( $(date +%s) - t0 )) s: rows $(wc -l < data/rft_r5.jsonl) $(tail -1 data/rft_r5.log | cut -c1-300)"
  /opt/epode_vllm/serve.sh stop
  $PY /opt/think/prep_r6.py > data/prep_r6.log 2>&1; say "F: prep_r6: $(tr '\n' ';' < data/prep_r6.log | cut -c1-700)"
  TAGS=text $PY build_ds.py data/sft_r6.jsonl 0.10 data/rft_r5_clean.jsonl data/teacher_short_r6.jsonl data/code_replay.jsonl > data/sft_r6.report 2>&1
  say "F: r6 data $(tail -1 data/sft_r6.report): $(grep ' rows ' data/sft_r6.report | awk '{print $2"="$4}' | tr '\n' ' ' | cut -c1-500)"
  TOK=$(tail -1 data/sft_r6.report | awk '{print $NF}')
  if [ "${TOK:-0}" -gt 2000000 ]; then train r6 $R5 data/sft_r6.jsonl 5e-6 1; else say "F: too little r6 data"; fi
else say "F: r5 serve failed"; fi
# ---- G
R6=$(ls -t $K/runs/r6/step_*.pt 2>/dev/null | head -1)
if [ -n "$R6" ]; then gpu_free
  if EV_SEQS=512 /opt/epode_vllm/serve.sh start $R6; then cd $K
    EV_TAGS=text $PY eval_think.py evals/r6_think.json think > evals/r6_think.log 2>&1; say "r6 greedy: $(grep EVAL evals/r6_think.log | cut -c12-75 | tr '\n' ';')"
    maj8 r6; /opt/epode_vllm/serve.sh stop
  else say "r6: serve failed"; fi
fi
gpu_free; start_teacher && { judge r5; [ -n "$R6" ] && judge r6; }
$PY /opt/think/summarize_night.py >> $L 2>&1; say "G: summary written to /opt/think/NIGHT_RESULTS_20261218.md"
# ---- E
pgrep -f "vllm serve /opt/teacher" > /dev/null || { gpu_free; start_teacher; }
cd $T; say "E: teacher generation resumes"
TG_K=1 TG_MAXTOK=3500 TG_CONC=256 $PY teacher_gen_v2.py problems_full.jsonl teacher.jsonl >> teacher.log 2>&1; say "E: teacher generation ended rc=$?"
stop_teacher; rm -f $K/GPU_BUSY; say "E: teacher stopped, GPU_BUSY cleared"
$PY /opt/think/summarize_night.py >> $L 2>&1; say "night chain v4 done"
