#!/bin/bash
# N4 maths / code distillation (2026-11-27. Teacher Qwen3.6-35B-A3B NVFP4, two
# engines (as N3; second engine started only after the first one reports, the first runs at UTIL 0.42 so profiling is stable).
# Starts when the soup grid has finished. Then verify_n4.py (Math-Verify / unit tests) and decon_chat.py. Writes N4_DONE.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0 VLLM_TUNED_CONFIG_FOLDER=/opt/saga_loop/vllm_tuned
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; PT=/opt/omni-tide-20261102/.venv/bin/python; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; N=$DI/n4; LOG=/opt/saga_loop/logs/gen_n4.log; M=/opt/saga_chat/data/mix; RC=/opt/keyframe-v12-20261106/runs17/chat
T=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4; say() { echo "$(date -u +%T) N4 $*" >> $LOG; }
until [ -s $N/in.jsonl ] && grep -q N4_PROMPTS /opt/saga_loop/logs/build_n4.log; do sleep 30; done
say "prompts: $(grep N4_PROMPTS /opt/saga_loop/logs/build_n4.log)"
until grep -q GRID_DONE /opt/saga_loop/logs/soup_grid.log 2>/dev/null; do sleep 60; done
until grep -q N4_PROMPTS /opt/saga_loop/logs/build_n4_code.log 2>/dev/null || ! pgrep -f build_n4_code.py > /dev/null; do sleep 20; done
[ -s $N/in2.jsonl ] && ! grep -q n4codeb $N/in.jsonl && cat $N/in2.jsonl >> $N/in.jsonl   # second code scan (all KodCode docs)
say "prompts incl. second code scan: $(grep N4_PROMPTS /opt/saga_loop/logs/build_n4_code.log 2>/dev/null); $(wc -l < $N/in.jsonl) items"
cd $DI; pids=()
for k in 0 1; do
  P=("0-42,172-214" "43-85,215-257")
  env TEACHER=$T NOMM=0 UTIL=0.42 MAXSEQS=1024 MAXTOK=3072 INFLIGHT=4096 SHARD=$k NSHARD=2 taskset -c ${P[$k]} $V gen_chat.py $N/in.jsonl $N/out.jsonl > $N/out.s$k.log 2>&1 &
  pids+=($!); until grep -aq "^GENCHAT [0-9]" $N/out.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
done
for p in "${pids[@]}"; do wait $p; done
for k in 0 1; do grep -a "^GENCHAT_DONE" $N/out.s$k.log >> $LOG; done
cat $N/out.jsonl.s0 $N/out.jsonl.s1 > $N/out.jsonl
$CPU $VV $DI/verify_n4.py $N/out.jsonl >> $LOG 2>&1
cd $RC; for k in gsm math code codecomp; do $CPU $PT decon_chat.py check $M/v7_n4_$k.jsonl $M/v7_n4_$k.clean.jsonl 2>&1 | tail -1 >> $LOG; done
say N4_DONE
