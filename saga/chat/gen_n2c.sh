#!/bin/bash
# N2 resume with higher throughput (2026-11-27, quality first, full N2).
# Same generator, teacher, mix, seed, sampling and gates as gen_en500b.sh's N2 (resumes from OUT.done). Changes, engine only:
#  * Mamba selective_state_update launch config: vLLM ships none for B300 ("Using default Mamba SSU config"); the bundled B200
#    float32 table (same Blackwell SM100 family) is supplied through VLLM_TUNED_CONFIG_FOLDER
#  * MAXSEQS from env (default 1024 here; KV room is 1312 x 8192-token requests)
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
export VLLM_TUNED_CONFIG_FOLDER=/opt/saga_loop/vllm_tuned
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; PIN="taskset -c 0-85,172-257"; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; O=$DI/out; LOG=/opt/saga_loop/logs/gen_en500.log; cd $DI
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4; M2=en_sci_mcq:70000,en_multihop:30000,en_logic:30000
echo "PHASE N2 resume $(date -u +%T) MAXSEQS=${MAXSEQS:-1024} SSU-config=B200 table" >> $LOG
[ -f $O/en500_N2.log ] && mv $O/en500_N2.log $O/en500_N2.log.prev_$(date -u +%H%M)
env TEACHER=$NM INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=${MAXSEQS:-1024} BATCHTOK=32768 INFLIGHT=4096 DROPS=1 NOMM=1 THINK=1 MAXTOK=6144 \
  $PIN $V distill_gen2_en_g.py $O/en500_N2.jsonl $M2 41 > $O/en500_N2.log 2>&1 || { echo "FAIL phase N2 (resume)" >> $LOG; exit 1; }
grep -a "^GEN2_DONE" $O/en500_N2.log >> $LOG
f=$O/en500_N2.jsonl
( $CPU $VV $DI/verify_if.py $f ${f%.jsonl}.v1.jsonl && $CPU $VV $DI/verify_math.py ${f%.jsonl}.v1.jsonl ${f%.jsonl}.ver.jsonl \
  && python3 /opt/saga_loop/code/probe_sum.py ${f%.jsonl}.ver.jsonl $M2 $(basename $f) ) >> $LOG 2>&1
echo "EN500_DONE $(date -u +%T)" >> $LOG
