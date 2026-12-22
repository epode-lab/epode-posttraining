#!/bin/bash
# night_chain3.sh (= v2 + fast generation validation at the start of B) (PRO 6000, 2026-12-18; unattended overnight chain: best possible thinking model, every step run to the end).
# Recipe from the literature (small-model learnability gap -> Mix Distillation of long teacher CoT with short CoT; several teacher
# samples per question; rejection-sampled SFT that keeps the SHORTEST correct solution to curb overthinking):
#   A. teacher (Qwen3.6-35B-A3B) generation for up to TEACHER_HOURS (default 5)
#   B. teacher stopped; watch_cont evaluates new H200 checkpoints with the GPU free (<= 2 h); ramp_steep_34750 merge + eval if 34,750 is in
#   C. r5 = Mix Distillation SFT from ramp_steep_34250: teacher long traces + the base's own short verified reasoning + 15% chat, 2 epochs
#   D. r5 evaluation: greedy 9 tasks, maj@8 (5 tasks), MATH-500 by level, teacher judge
#   F. r6 = rejection-sampled SFT: r5 solves 16,000 training problems (4 samples, logic needs 3/4 correct), the shortest correct
#      solution per problem is kept; r6 is trained from r5 on those plus the teacher traces (replay), lr 5e-6, 1 epoch
#   G. r6 evaluation (as D); summary table /opt/think/NIGHT_RESULTS_20261218.md
#   E. teacher generation resumes for the remaining problems
L=/opt/teacher/night.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
PY=/opt/omni-tide-20261102/.venv/bin/python; M=/opt/h200_run/merges; E=/opt/h200_run/evals; T=/opt/teacher; K=/opt/think
H=${TEACHER_HOURS:-5}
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
    --step-tok 131072 --micro-tok 8192 --save 100000 > runs/$1.out 2>&1; say "$1 training rc=$?: $(grep '"step"' runs/$1/log.jsonl | tail -1 | cut -c1-160)"; }
evaluate(){ # name
  CK=$(ls -t $K/runs/$1/step_*.pt 2>/dev/null | head -1); [ -n "$CK" ] || { say "$1: no checkpoint"; return 1; }
  gpu_free; cd $K
  if EV_SEQS=512 /opt/epode_vllm/serve.sh start $CK; then
    EV_TAGS=text $PY eval_think.py evals/$1_think.json think > evals/$1_think.log 2>&1; say "$1 greedy: $(grep EVAL evals/$1_think.log | cut -c12-75 | tr '\n' ';')"
    EV_TAGS=text EV_K=8 $PY eval_think.py evals/$1_think_maj8.json think gsm8k,math500,logiqa_en,mmlu,csqa > evals/$1_think_maj8.log 2>&1; say "$1 maj@8: $(grep EVAL evals/$1_think_maj8.log | cut -c12-90 | tr '\n' ';')"
  else say "$1: serve failed"; return 1; fi; }
judge(){ # name (teacher server must be up)
  cd $K; $PY judge_think.py evals/$1_think.json gsm8k,math500,logiqa_en > evals/$1_judge.log 2>&1; say "$1 judge: $(grep JUDGE evals/$1_judge.log | tr '\n' ';' | cut -c1-400)"; }

touch /opt/think/GPU_BUSY; say "night chain v2 armed (GPU_BUSY set: watch_cont evaluations wait); waits for the last10 study to resume the teacher"
until grep -q "teacher generation resumes" $T/prep.log; do sleep 60; done
# ---- A
END=$(( $(date +%s) + H * 3600 )); say "A: teacher window ${H} h (kept rows now $(wc -l < $T/teacher.jsonl))"
while [ $(date +%s) -lt $END ] && pgrep -f "teacher_gen_v2.py problems_full.jsonl" > /dev/null; do sleep 120; done
stop_teacher; say "A done: kept rows $(wc -l < $T/teacher.jsonl), attempted $(wc -l < $T/teacher.jsonl.attempted 2>/dev/null)"
# ---- B
gpu_free; [ -f /opt/h200_run/FAST_GEN_OK ] || bash /opt/h200_run/fast_gen_validate.sh   # 12-18: validate the vLLM generation path first
rm -f /opt/think/GPU_BUSY; say "B: GPU_BUSY cleared for watch_cont"; sleep 300; t0=$(date +%s)
while pgrep -f "eval_h200.sh cont" > /dev/null && [ $(( $(date +%s) - t0 )) -lt 7200 ]; do sleep 60; done
say "B: checkpoints evaluated: $(ls /opt/cont/done | tr '\n' ' ')"; touch /opt/think/GPU_BUSY
if [ -f /opt/cont/done/34750 ] && [ -s $E/cont34750/model.pt ] && [ -s $M/ramp_steep_34500.pt ] && [ ! -s $M/ramp_steep_34750.pt ]; then
  nice -n 10 $PY $M/make_merge.py $M/ramp_steep_34750.pt $M/ramp_steep_34500.pt:120 $E/cont34750/model.pt:21 >> $M/make_ramp_34750.log 2>&1; say "B: ramp_steep_34750 merge rc=$?"
  if [ -s $M/ramp_steep_34750.pt ]; then
    (cd $M && md5sum ramp_steep_34750.pt | cut -d' ' -f1 > ramp_steep_34750.pt.md5ok); gpu_free
    W=2 bash /opt/h200_run/eval_h200.sh ramp_steep_34750 $M/ramp_steep_34750.pt; say "B: ramp_steep_34750 core eval done"
    W=1 BPB=0 bash /opt/h200_run/eval_h200.sh ramp_steep_34750 $M/ramp_steep_34750.pt /opt/h200_run/lmmlupro_unit.tsv; say "B: ramp_steep_34750 MMLU-Pro: $(grep -h '^FLAGEVAL' $E/ramp_steep_34750/units/lmmlupro5.log | head -1)"
  fi
fi
# ---- C: r5 Mix Distillation
cd $K
TAGS=text $PY build_ds.py data/sft_r5.jsonl 0.15 $T/teacher.jsonl data/ds_base.jsonl data/ds_base_part0.jsonl > data/sft_r5.report 2>&1
say "C: r5 data $(tail -1 data/sft_r5.report): $(grep ' rows ' data/sft_r5.report | awk '{print $2"="$4}' | tr '\n' ' ' | cut -c1-500)"
TOK=$(tail -1 data/sft_r5.report | awk '{print $NF}')
if [ "${TOK:-0}" -gt 2000000 ]; then train r5 $M/ramp_steep_34250.pt data/sft_r5.jsonl 1e-5 2; else say "C: too little data, r5 skipped"; fi
# ---- D
if evaluate r5; then /opt/epode_vllm/serve.sh stop; fi
# ---- F: r6 rejection-sampled SFT (shortest correct, r5 samples itself)
R5=$(ls -t $K/runs/r5/step_*.pt 2>/dev/null | head -1)
if [ -n "$R5" ]; then
  gpu_free
  if EV_SEQS=512 /opt/epode_vllm/serve.sh start $R5; then
    cd $K; rm -f data/rft_r5.jsonl
    DS_THINK=1 DS_TAGS=text DS_SHORTEST=1 DS_KEEP=1 DS_LIMIT=16000 DS_SKIP=ds_csqa,ds_mbpp,ds_synth_fn \
      $PY /opt/think/distill_v4.py data/rft_r5.jsonl > data/rft_r5.log 2>&1; say "F: r5 self-sampling rc=$?: rows $(wc -l < data/rft_r5.jsonl) $(tail -1 data/rft_r5.log | cut -c1-300)"
    /opt/epode_vllm/serve.sh stop
    TAGS=text $PY build_ds.py data/sft_r6.jsonl 0.10 data/rft_r5.jsonl $T/teacher.jsonl > data/sft_r6.report 2>&1; say "F: r6 data $(tail -1 data/sft_r6.report)"
    TOK=$(tail -1 data/sft_r6.report | awk '{print $NF}')
    [ "${TOK:-0}" -gt 2000000 ] && train r6 $R5 data/sft_r6.jsonl 5e-6 1
  else say "F: r5 serve failed"; fi
fi
# ---- G
if evaluate r6; then /opt/epode_vllm/serve.sh stop; fi
gpu_free; start_teacher && { judge r5; judge r6; }
$PY /opt/think/summarize_night.py >> $L 2>&1; say "G: summary written to /opt/think/NIGHT_RESULTS_20261218.md"
# ---- E
pgrep -f "vllm serve /opt/teacher" > /dev/null || { gpu_free; start_teacher; }
cd $T; say "E: teacher generation resumes"
TG_K=1 TG_MAXTOK=3500 TG_CONC=256 $PY teacher_gen_v2.py problems_full.jsonl teacher.jsonl >> teacher.log 2>&1; say "E: teacher generation ended rc=$?"
stop_teacher; rm -f /opt/think/GPU_BUSY; say "E: teacher stopped, GPU_BUSY cleared (watch_cont evaluates pending checkpoints; the sampling factory stays held by KEEP_HOLD)"
$PY /opt/think/summarize_night.py >> $L 2>&1; say "night chain v2 done"
