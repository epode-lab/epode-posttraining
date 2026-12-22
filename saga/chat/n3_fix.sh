#!/bin/bash
# N3 fixes (2026-11-27 12:20): (1) the second-turn shard 1 engine failed in vLLM memory profiling (shard 0 freed memory meanwhile):
# rerun it (resumable) with a smaller share so it fits next to the special-token test; verify; decon; append to v6_n3_mt.
# (2) second-chance decon for rows removed only through the IFEval constraint templates (n3_recheck.py). Writes N3_FIX_DONE.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0 VLLM_TUNED_CONFIG_FOLDER=/opt/saga_loop/vllm_tuned
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; PT=/opt/omni-tide-20261102/.venv/bin/python; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; N=$DI/n3; LOG=/opt/saga_loop/logs/gen_n3.log; M=/opt/saga_chat/data/mix; RC=/opt/keyframe-v12-20261106/runs17/chat
say() { echo "$(date -u +%T) N3FIX $*" >> $LOG; }
cd $RC
for k in ifhard iflang mt; do
  $CPU python3 /opt/saga_loop/code/n3_recheck.py prep $k $N/re_$k.jsonl >> $LOG 2>&1
  $CPU $PT decon_chat.py check $N/re_$k.jsonl $N/re_$k.clean.jsonl 2>&1 | tail -1 >> $LOG
  python3 /opt/saga_loop/code/n3_recheck.py merge $k $N/re_$k.clean.jsonl >> $LOG 2>&1
done
cd $DI
for t in 1 2 3; do
  env TEACHER=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4 NOMM=0 UTIL=0.30 MAXSEQS=768 MAXTOK=2048 INFLIGHT=4096 SHARD=1 NSHARD=2 \
    taskset -c 43-85,215-257 $V gen_chat.py $N/mt2.jsonl $N/B.out.jsonl > $N/B.out.jsonl.s1.log.r$t 2>&1 && break
  say "mt2 shard 1 attempt $t failed: $(grep -a -m1 -E 'Error' $N/B.out.jsonl.s1.log.r$t | cut -c1-160)"; sleep 60
done
grep -a "^GENCHAT_DONE" $N/B.out.jsonl.s1.log.r* | tail -1 >> $LOG
$CPU $VV verify_n3.py $N/B.out.jsonl.s1 $N/B1.ver.jsonl >> $LOG 2>&1
python3 - $N <<'PY'
import json, sys
N = sys.argv[1]
with open(f'{N}/mt_b1.jsonl', 'w') as fo:
    for l in open(f'{N}/B1.ver.jsonl'):
        r = json.loads(l); fo.write(json.dumps(dict(id=r['id'], src='n3_mt', lang='en', messages=r['messages']), ensure_ascii=False) + '\n')
PY
cd $RC; $CPU $PT decon_chat.py check $N/mt_b1.jsonl $N/mt_b1.clean.jsonl 2>&1 | tail -1 >> $LOG
cd $DI; cp $M/v6_n3_mt.clean.jsonl.removed.jsonl $M/v6_n3_mt.clean.jsonl.removed.part1.jsonl
cp $N/mt_b1.clean.jsonl.removed.jsonl $M/v6_n3_mt.clean.jsonl.removed.jsonl
python3 /opt/saga_loop/code/n3_recheck.py prep mt $N/re_mt_b1.jsonl >> $LOG 2>&1
cd $RC; $CPU $PT decon_chat.py check $N/re_mt_b1.jsonl $N/re_mt_b1.clean.jsonl 2>&1 | tail -1 >> $LOG
cat $N/mt_b1.clean.jsonl >> $M/v6_n3_mt.clean.jsonl
python3 /opt/saga_loop/code/n3_recheck.py merge mt $N/re_mt_b1.clean.jsonl >> $LOG 2>&1
say "rows now: $(wc -l < $M/v6_n3_ifhard.clean.jsonl) ifhard, $(wc -l < $M/v6_n3_iflang.clean.jsonl) iflang, $(wc -l < $M/v6_n3_mt.clean.jsonl) mt"
say N3_FIX_DONE
