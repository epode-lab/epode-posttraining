#!/bin/bash
# a100_farm.sh (2x A100 pod): keeps both GPUs busy with verified sampling from the s030 chat model on the RL pools, served by the two
# one-GPU vLLM replicas (ports 8399/8400). Per problem: 8 answers at temperature 1.0 (top-p 0.95, up to 640 tokens), each verified
# (maths: final answer; code: tests run to the end; instructions: all constraints). Gives (1) the pass rate of every prompt, so RL can
# keep only prompts with signal (0 < pass < 1), (2) shortest correct answers for rejection-sampling SFT, (3) on-policy pairs for DPO.
# Pools are cut into shards of 10,000 problems; a finished shard has a .done file and is skipped on restart. Order: code, if, math.
W=/root/work; F=$W/farm; L=$F/farm.log; PY=/opt/omni-tide-20261102/.venv/bin/python; mkdir -p $F/shards $F/out
export PT_VLLM_URL=http://127.0.0.1:8399/v1/completions,http://127.0.0.1:8400/v1/completions PT_VLLM_MODEL=odyssey-s030 PT_CONC=256
export PT_LIB=$W/posttrain_b300_backup/code:$W/posttrain_v1/code:$W/posttrain_v1/pylib HF_HOME=$W/hf_home XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp HF_HUB_OFFLINE=1
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
until grep -q "MODES2_DONE" $W/bench/modes.log 2>/dev/null; do sleep 30; done
for i in $(seq 1 60); do ok=0; for port in 8399 8400; do curl -s -m 5 http://127.0.0.1:$port/health > /dev/null && ok=$((ok + 1)); done; [ $ok = 2 ] && break; sleep 10; done
[ $ok = 2 ] || { say "replicas not up, farm not started"; exit 1; }
for k in code if math; do [ -e $F/shards/${k}_000.jsonl ] || split -d -a 3 -l 10000 --additional-suffix=.jsonl $W/pt/pools/$k.jsonl $F/shards/${k}_; done
say "FARM_START shards: $(ls $F/shards | wc -l)"
for k in code if math; do for s in $F/shards/${k}_*.jsonl; do
  b=$(basename $s .jsonl); [ -e $F/out/$b.done ] && continue
  for g in 0 1; do curl -s -m 10 http://127.0.0.1:$((8399 + g))/health > /dev/null || { say "replica $g down, stop"; exit 1; }; done
  $PY $W/pt/sampler/pt_sample.py $s $F/out/$b.jsonl 8 0 1.0 640 > $F/out/$b.log 2>&1 && grep -q PT_SAMPLE $F/out/$b.log && touch $F/out/$b.done
  say "$b: $(grep PT_SAMPLE $F/out/$b.log | cut -c1-260 || tail -2 $F/out/$b.log | cut -c1-200)"
done; done; say "FARM_DONE"
