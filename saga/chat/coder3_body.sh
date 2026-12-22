until grep -q SOUP_DONE $L/logs/chatsoup.log 2>/dev/null; do sleep 30; done
B=coder2_x24q; ckb=$S/runs/$B/step_000170.pt; Y=$D/dpo/coder2; mkdir -p $Y /dev/shm/hfx
[ -s $Y/prompts.jsonl ] || cp $D/dpo/v4if/prompts_mc.jsonl $Y/prompts.jsonl
cd $RC
if [ ! -s $Y/samples.jsonl ]; then
  for k in 0 1 2; do
    PYTHONPATH=$S/vplug $VP $L/code/sample_dpo3m.py $S/hfx/$B $Y/prompts.jsonl $Y/samples.s$k.jsonl --n 6 --util 0.28 --shard $k/3 > $Y/sample.s$k.log 2>&1 &
    until grep -aq "Processed prompts" $Y/sample.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
  done
  wait; cat $Y/samples.s0.jsonl $Y/samples.s1.jsonl $Y/samples.s2.jsonl > $Y/samples.jsonl
fi
[ -s $Y/pairs_mc.jsonl ] || $CPU $VP $L/code/judge_dpo3m.py $Y/samples.jsonl $Y/pairs_mc.jsonl 2>&1 | grep DPO3M_PAIRS >> $LG
cd $RC; [ -s $Y/loop.jsonl ] || PYTHONPATH=$S/vplug $VP greedy_loop_pairs.py $S/hfx/$B $Y/loop.jsonl $M/v6_n3_ifhard.clean.jsonl $M/v5_distill_if_follow.sel.jsonl --max 2000 >> $LG 2>&1
python3 - $Y <<'PYM' >> $LG
import json, random, sys
from collections import Counter
Y = sys.argv[1]; R = random.Random(28); rd = lambda f: [l for l in open(f"{Y}/{f}")]
rows = rd("pairs_mc.jsonl") + rd("loop.jsonl"); R.shuffle(rows); open(f"{Y}/pairs.jsonl", "w").writelines(rows)
print("PAIRS_CODER3", len(rows), dict(Counter(json.loads(l).get("src") for l in rows)))
PYM
m=coder3_x24q; cd $RC
[ -n "$(ls $S/runs/$m/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ckb --pairs $Y/pairs.jsonl --out $S/runs/$m --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$m.log 2>&1
ckm=$(ls -t $S/runs/$m/step_*.pt 2>/dev/null | head -1); [ -n "$ckm" ] || { say "coder3 DPO FAIL: $(tail -3 $S/logs/$m.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$m trained: $(grep '"step"' $S/logs/$m.log | tail -1 | cut -c1-200)"
EVAL_A $m $ckm; EVAL_B $m; GSMC $m
say CODER3_DONE
