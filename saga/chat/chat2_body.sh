JQ=/opt/vllm-q38b-venv/bin/python; TQ=/opt/vllm-q38-venv/bin/python; T=/opt/saga_loop/dl/qwen38_flash_next_nvfp4
G=$L/distill; Z=$D/dpo/chat5; mkdir -p $Z
until grep -q CODER2_DONE $L/logs/coder2.log 2>/dev/null; do sleep 30; done
TEACH() {   # gen_chat.py with Qwen3.8-Flash-Next NVFP4, one engine (124 GB of weights)
  ( cd $G; env TEACHER=$T NOMM=0 UTIL=0.88 MAXSEQS=1024 MAXTOK=$3 INFLIGHT=4096 SHARD=0 NSHARD=1 $TQ gen_chat.py $1 $2 > $2.log 2>&1 )
  grep -a GENCHAT_DONE $2.log | tail -1 | cut -c1-300 >> $LG
}
# ---- 1. user scripts (6,000 zh + 5,000 en), parsed + decontaminated against the chat eval suites ----
[ -s $Z/meta.jsonl ] || python3 $L/code/build_chat5.py $Z/meta.jsonl 6000 5000 >> $LG
[ -s $Z/meta.out.jsonl ] || TEACH $Z/meta.jsonl $Z/meta.out.jsonl 1024
[ -s $Z/t1.jsonl ] || python3 $L/code/parse_chat5.py scripts $Z/meta.out.jsonl $Z/t1.jsonl >> $LG
# ---- 2. the teacher answers turn by turn (context for the later turns, and the teacher candidate for the last turn) ----
for t in 1 2 3; do
  [ -s $Z/t$t.jsonl ] || break
  [ -s $Z/t$t.out.jsonl ] || TEACH $Z/t$t.jsonl $Z/t$t.out.jsonl 1536
  python3 $L/code/parse_chat5.py next $Z/t$t.out.jsonl $Z/t$((t + 1)).jsonl $Z/final.jsonl >> $LG
done
python3 - $Z <<'PYF' >> $LG
import json, sys
Z = sys.argv[1]; n = 0
with open(f'{Z}/prompts.jsonl', 'w') as fo:
    for l in open(f'{Z}/final.jsonl'):
        r = json.loads(l); r['teacher'] = r['messages'][-1]['content']; r['messages'] = r['messages'][:-1]; fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('CHAT5_PROMPTS', n)
PYF
say "chat5 conversations: $(wc -l < $Z/prompts.jsonl)"
# ---- 3. Saga Chat's own replies to the last turn (4 each, T 0.8), 3 instances ----
B=chat1_x24q; ckb=$S/runs/$B/step_000089.pt; cd $RC
if [ ! -s $Z/samples.jsonl ]; then
  for k in 0 1 2; do
    PYTHONPATH=$S/vplug $VP $L/code/sample_dpo3m.py $S/hfx/$B $Z/prompts.jsonl $Z/samples.s$k.jsonl --n 4 --util 0.28 --shard $k/3 > $Z/sample.s$k.log 2>&1 &
    until grep -aq "Processed prompts" $Z/sample.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
  done
  wait; cat $Z/samples.s0.jsonl $Z/samples.s1.jsonl $Z/samples.s2.jsonl > $Z/samples.jsonl
fi
# ---- 4. reward judge (Qwen3.6-35B-A3B, not the eval judge) -> chat-quality pairs ----
[ -s $Z/pairs_q.jsonl ] || ( cd $RC; $JQ $L/code/judge_chat5.py $Z/samples.jsonl $Z/pairs_q.jsonl --util 0.85 2>&1 | grep CHAT5_PAIRS >> $LG )
python3 - $Z $D/dpo/v4if <<'PYM' >> $LG
# chat-quality pairs + 2,500 IF pairs (keep the IFEval gain) + the anti-loop pairs
import json, random, sys
from collections import Counter
Z, X = sys.argv[1:3]; R = random.Random(28); rd = lambda f: [l for l in open(f)]
q = rd(f'{Z}/pairs_q.jsonl'); iff = rd(f'{X}/pairs_if.jsonl'); R.shuffle(iff)
rows = q + iff[:2500] + rd(f'{X}/loop.jsonl'); R.shuffle(rows); open(f'{Z}/pairs.jsonl', 'w').writelines(rows)
print('PAIRS_CHAT2', len(rows), dict(Counter(json.loads(l).get('src') for l in rows)))
PYM
# ---- 5. Chat DPO round 2 from Saga Chat (chat1) ----
n=chat2_x24q; cd $RC
[ -n "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ckb --pairs $Z/pairs.jsonl --out $S/runs/$n --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$n.log 2>&1
ckd=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ckd" ] || { say "chat2 DPO FAIL: $(tail -3 $S/logs/$n.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$n trained: $(grep '"step"' $S/logs/$n.log | tail -1 | cut -c1-200)"
EVAL_A $n $ckd; EVAL_B $n; GSMC $n
# ---- 6. chat suites, eval judge Qwen3.8-27B (absolute + pairwise vs DPO v3m and vs chat1) ----
cd $RC; PYTHONPATH=$S/vplug $VP chat_eval.py gen $n $S/hfx/$n --epode saga7b --util 0.5 >> $LG 2>&1
$JQ chat_eval.py score $n --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
$JQ chat_eval.py judge $n dpo3m_x24q --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-800 >> $LG
$JQ chat_eval.py judge $n chat1_x24q --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-800 >> $LG
say CHAT2_DONE
