#!/bin/bash
# N3 chat distillation (2026-11-27. Teacher Qwen3.6-35B-A3B NVFP4
# (Apache 2.0; best non-thinking quality in the teacher test: MMLU-Pro 66.2, recall 98.0 / 90.5), two engines on the GPU as for N2.
#  A: ifhard 40k + iflang 10k + mt1 20k (single turn)  ->  verify_n3.py (IFEval checkers)  ->  mt2 follow-ups from the mt1 answers
#  B: mt2 (second turn, half with a checkable constraint) -> verify_n3.py
#  then decon_chat.py against every scored set; outputs /opt/saga_chat/data/mix/v6_n3_{ifhard,iflang,mt}.clean.jsonl
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
export VLLM_TUNED_CONFIG_FOLDER=/opt/saga_loop/vllm_tuned
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; N=$DI/n3; LOG=/opt/saga_loop/logs/gen_n3.log; M=/opt/saga_chat/data/mix; RC=/opt/keyframe-v12-20261106/runs17/chat
T=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4; cd $DI
say() { echo "$(date -u +%T) N3 $*" >> $LOG; }
until [ -s $N/mt1.jsonl ]; do sleep 30; done
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do      # orphaned vLLM engines of earlier generators only
  [ "$(ps -o ppid= -p $p | tr -d ' ')" = 1 ] && ps -o args= -p $p | grep -q EngineCore && kill $p; done
RUN() {   # RUN IN OUT : two engines, merge shards
  local IN=$1 OUT=$2 PINS=("0-42,172-214" "43-85,215-257") pids=()
  for k in 0 1; do
    env TEACHER=$T NOMM=0 UTIL=0.42 MAXSEQS=1024 MAXTOK=2048 INFLIGHT=4096 SHARD=$k NSHARD=2 taskset -c ${PINS[$k]} $V gen_chat.py $IN $OUT > $OUT.s$k.log 2>&1 &
    pids+=($!); until grep -aq "^GENCHAT [0-9]" $OUT.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
  done
  for p in "${pids[@]}"; do wait $p; done
  for k in 0 1; do grep -a "^GENCHAT_DONE" $OUT.s$k.log >> $LOG; cat $OUT.s$k >> $OUT; done
}
say "start: $(wc -l < $N/ifhard.jsonl) ifhard, $(wc -l < $N/iflang.jsonl) iflang, $(wc -l < $N/mt1.jsonl) mt1; teacher $T"
cat $N/ifhard.jsonl $N/iflang.jsonl $N/mt1.jsonl > $N/A.in.jsonl
[ -s $N/A.out.jsonl ] || RUN $N/A.in.jsonl $N/A.out.jsonl
$CPU $VV verify_n3.py $N/A.out.jsonl $N/A.ver.jsonl >> $LOG 2>&1
grep '"kind": "mt1"' $N/A.ver.jsonl > $N/mt1.out.jsonl; $VV /opt/saga_loop/code/build_n3_mt2.py $N/mt1.out.jsonl $N/mt2.jsonl >> $LOG 2>&1
[ -s $N/B.out.jsonl ] || RUN $N/mt2.jsonl $N/B.out.jsonl
$CPU $VV verify_n3.py $N/B.out.jsonl $N/B.ver.jsonl >> $LOG 2>&1
python3 - $N <<'PY' >> $LOG
import json, sys
N = sys.argv[1]; M = '/opt/saga_chat/data/mix'; out = {k: open(f'{M}/v6_n3_{k}.jsonl', 'w') for k in ('ifhard', 'iflang', 'mt')}; c = {}
for f, kinds in ((f'{N}/A.ver.jsonl', ('ifhard', 'iflang')), (f'{N}/B.ver.jsonl', ('mt2',))):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] not in kinds: continue
        k = 'mt' if r['kind'] == 'mt2' else r['kind']
        out[k].write(json.dumps(dict(id=r['id'], src=f'n3_{k}', lang='multi' if k == 'iflang' else 'en', messages=r['messages']), ensure_ascii=False) + '\n')
        c[k] = c.get(k, 0) + 1
print('N3_ROWS', json.dumps(c))
PY
cd $RC
for k in ifhard iflang mt; do $CPU /opt/omni-tide-20261102/.venv/bin/python decon_chat.py check $M/v6_n3_$k.jsonl $M/v6_n3_$k.clean.jsonl 2>&1 | tail -1 >> $LOG; done
say N3_DONE
