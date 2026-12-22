until grep -q DPO3MC_DONE $L/logs/dpo3mc.log 2>/dev/null; do sleep 30; done
VP=/opt/vllm-venv/bin/python; CPU="taskset -c 86-171,258-343"
# ---------------- 1. SFT v4 from x24q (F3 special-token rows, emb-lr 1e-4, lr 1e-4, one pass) ----------------
FIX=$L/ckpt/x24q_tokfix_end.f16.pt; n=sft4_x24q
SPEC="$M/v2_canto_rw_full.clean.jsonl=2,$M/v2_canto_if_full.clean.jsonl=2,$M/v2_canto_hon.clean.jsonl=2,$M/v2_canto_mathcode.clean.jsonl=1,$M/v3_canto_if3_new.clean.jsonl=2,$M/v3_canto_if3_long.clean.jsonl=2,$M/v4_canto_rlvr.noleak.jsonl=2,$M/mcq.clean.jsonl=1,$M/teacher_if.jsonl=2"
# SFT v3 sets kept as they were; math_worked / multistep (long LaTeX maths) -> N5 concise maths; code_kod (reward-model
# selected, untested) -> N1 code that passes its tests + N4 tested code
for t in code_sol if_follow sem_nli items_qa items_daily items_cs items_scimcq items_logic; do SPEC="$SPEC,$M/v5_distill_$t.sel.jsonl=1"; done
for f in v5_if_lang.clean v6_n3_ifhard.clean v6_n3_iflang.clean v6_n3_mt.clean; do SPEC="$SPEC,$M/$f.jsonl=1"; done
SPEC="$SPEC,$M/v8_n5_gsm.clean.jsonl=1.5,$M/v8_n5_math.clean.jsonl=1.5,$M/v7_n1code_pass.jsonl=0.7,$M/v7_n4_code.clean.jsonl=1"
cd $RC
if [ -z "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ]; then
  [ -s $D/pack_v4/meta.json ] || [ -n "$(ls $D/pack_v4 2>/dev/null)" ] || \
    $PY pack_sft.py --kind saga7b --spec "$SPEC" --out $D/pack_v4 --replay $D/replay_v31.u32 --replay-share 0.25 --seq 4096 | grep -E "PACKED|SRC" >> $LG
  ROWS=$(grep 'PACKED .*pack_v4 ' $LG | tail -1 | grep -o '"rows": [0-9]*' | grep -o '[0-9]*')
  STEPS=$(( ROWS / 64 )); say "pack v4: $ROWS rows -> $STEPS steps; init $FIX"
  $PY train_chat.py --kind saga7b --init $FIX --data $D/pack_v4 --out $S/runs/$n --steps $STEPS \
    --micro 4 --accum 16 --lr 1e-4 --emb-lr 1e-4 --warmup 20 --save-every $STEPS --val-every $(( STEPS / 4 )) > $S/logs/$n.log 2>&1
fi
ck4=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ck4" ] || { say "SFT v4 FAIL: $(tail -3 $S/logs/$n.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$n trained: $(grep val_loss $S/logs/$n.log | tail -1 | cut -c1-120)"
EVAL $n $ck4
say SFT4_DONE
# ---------------- 2. on-policy DPO from SFT v4: maths / code (Math-Verify, unit tests) + IF (IFEval checkers) + loops -------
B=$n; X=$D/dpo/v4if; mkdir -p $X
[ -s $X/prompts_mc.jsonl ] || cp $D/dpo/v3mc/prompts.jsonl $X/prompts_mc.jsonl    # DPO v3m prompts not in any SFT set
[ -s $X/prompts_if.jsonl ] || $CPU $VP $L/code/build_if5.py $X/prompts_if.jsonl 6000 2>&1 | grep IF5_PROMPTS >> $LG
[ -s $X/prompts.jsonl ] || cat $X/prompts_mc.jsonl $X/prompts_if.jsonl > $X/prompts.jsonl
say "DPO prompts: $(wc -l < $X/prompts.jsonl) from $B ($ck4)"
cd $RC
if [ ! -s $X/samples.jsonl ]; then   # 3 instances (each CPU-bound at ~30% GPU), started one after another so vLLM profiling is stable
  for k in 0 1 2; do
    PYTHONPATH=$S/vplug:$PYTHONPATH $VP $L/code/sample_dpo3m.py $S/hfx/$B $X/prompts.jsonl $X/samples.s$k.jsonl --n 6 --util 0.28 --shard $k/3 > $X/sample.s$k.log 2>&1 &
    until grep -aq "Processed prompts" $X/sample.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
  done
  wait; cat $X/samples.s0.jsonl $X/samples.s1.jsonl $X/samples.s2.jsonl > $X/samples.jsonl
fi
grep -q . $X/samples.jsonl || { say "sampling failed"; exit 1; }
python3 - $X <<'PYS'
import json, sys
X = sys.argv[1]; a = open(f'{X}/samples_mc.jsonl', 'w'); b = open(f'{X}/samples_if.jsonl', 'w')
for l in open(f'{X}/samples.jsonl'): (a if json.loads(l)['kind'] in ('math', 'code') else b).write(l)
PYS
[ -s $X/pairs_mc.jsonl ] || $CPU $VP $L/code/judge_dpo3m.py $X/samples_mc.jsonl $X/pairs_mc.jsonl 2>&1 | grep DPO3M_PAIRS >> $LG
[ -s $X/pairs_if.jsonl ] || $CPU $VP $L/code/judge_if.py $X/samples_if.jsonl $X/pairs_if.jsonl 2>&1 | grep IF_PAIRS >> $LG
[ -s $X/loop.jsonl ] || PYTHONPATH=$S/vplug:$PYTHONPATH $VP greedy_loop_pairs.py $S/hfx/$B $X/loop.jsonl \
    $M/v6_n3_ifhard.clean.jsonl $M/v6_n3_iflang.clean.jsonl $M/v5_distill_if_follow.sel.jsonl --max 4000 >> $LG 2>&1
python3 - $X <<'PYM' >> $LG
# maths pairs capped at 3,000 (dpo3mc: 4,406 maths pairs moved chat GSM8K 71.4 -> 69.4); IF up to 6,000; all code and loop pairs
import json, random, sys
from collections import Counter
X = sys.argv[1]; R = random.Random(28)
rd = lambda f: [l for l in open(f'{X}/{f}')]
mc = rd('pairs_mc.jsonl'); math = [l for l in mc if json.loads(l)['src'] == 'onpolicy_math']; code = [l for l in mc if l not in set(math)]
iff = rd('pairs_if.jsonl'); R.shuffle(math); R.shuffle(iff)
rows = math[:3000] + code + iff[:6000] + rd('loop.jsonl'); R.shuffle(rows); open(f'{X}/pairs.jsonl', 'w').writelines(rows)
print('PAIRS_V4IF', len(rows), dict(Counter(json.loads(l).get('src') for l in rows)))
PYM
n=dpoif_x24q; cd $RC
[ -n "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ck4 --pairs $X/pairs.jsonl --out $S/runs/$n --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$n.log 2>&1
ckd=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ckd" ] || { say "DPO v4if FAIL: $(tail -3 $S/logs/$n.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$n trained: $(grep '"step"' $S/logs/$n.log | tail -1 | cut -c1-200)"
EVAL $n $ckd
say V4_DONE
