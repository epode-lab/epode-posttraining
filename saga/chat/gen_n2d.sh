#!/bin/bash
# N2 with two engines on the one GPU (2026-11-27. A single vLLM engine core was CPU-bound (~91% of one
# core) with the GPU at 70-80%; two engines (half the memory each) overlap their scheduling. Same generator logic, teacher, mix,
# seed, sampling and gates (distill_gen2_en_s.py = distill_gen2_en_g.py + sharding), resumes from every .done file. The B300 Mamba
# SSU table (B200 copy) stays. When both shards finish, their files are appended to the phase files and the usual post step runs.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
export VLLM_TUNED_CONFIG_FOLDER=/opt/saga_loop/vllm_tuned
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; O=$DI/out; LOG=/opt/saga_loop/logs/gen_en500.log; cd $DI
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4; M2=en_sci_mcq:70000,en_multihop:30000,en_logic:30000; f=$O/en500_N2.jsonl
NS=${NSHARD:-2}; UT=${UTIL:-0.46}
echo "PHASE N2 resume $(date -u +%T) NSHARD=$NS UTIL=$UT MAXSEQS=${MAXSEQS:-1024} SSU=B200 table" >> $LOG
PINS=("0-42,172-214" "43-85,215-257" "0-28,172-200" "29-57,201-229")
pids=()
for k in $(seq 0 $((NS - 1))); do
  [ -f $O/en500_N2.s$k.log ] && mv $O/en500_N2.s$k.log $O/en500_N2.s$k.log.prev_$(date -u +%H%M)
  env TEACHER=$NM INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=${MAXSEQS:-1024} BATCHTOK=32768 INFLIGHT=4096 DROPS=1 NOMM=1 THINK=1 MAXTOK=6144 \
    UTIL=$UT SHARD=$k NSHARD=$NS taskset -c ${PINS[$k]} $V distill_gen2_en_s.py $f $M2 41 > $O/en500_N2.s$k.log 2>&1 &
  pids+=($!)
  until grep -aq "^GEN2 [0-9]" $O/en500_N2.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done   # stagger: next engine profiles after this one is up
done
ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || { echo "FAIL phase N2 (sharded): $(tail -2 $O/en500_N2.s*.log | tr '\n' ' ' | cut -c1-300)" >> $LOG; exit 1; }
for k in $(seq 0 $((NS - 1))); do
  grep -a "^GEN2_DONE" $O/en500_N2.s$k.log >> $LOG
  cat $f.s$k >> $f; cat $f.s$k.done >> $f.done; cat $f.s$k.drops >> $f.drops
  mv $f.s$k $f.s$k.merged; mv $f.s$k.done $f.s$k.done.merged; mv $f.s$k.drops $f.s$k.drops.merged
done
echo "N2 shards merged: $(wc -l < $f) kept records, $(wc -l < $f.done) done" >> $LOG
( $CPU $VV $DI/verify_if.py $f ${f%.jsonl}.v1.jsonl && $CPU $VV $DI/verify_math.py ${f%.jsonl}.v1.jsonl ${f%.jsonl}.ver.jsonl \
  && python3 /opt/saga_loop/code/probe_sum.py ${f%.jsonl}.ver.jsonl $M2 $(basename $f) ) >> $LOG 2>&1
echo "EN500_DONE $(date -u +%T)" >> $LOG
