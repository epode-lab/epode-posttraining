until grep -q CHATV5_DONE $L/logs/chatv5.log 2>/dev/null; do sleep 30; done
JQ=/opt/vllm-q38b-venv/bin/python; TQ=/opt/vllm-q38-venv/bin/python; T=/opt/saga_loop/dl/qwen38_flash_next_nvfp4
G=$L/distill; Z=$D/code6; mkdir -p $Z /dev/shm/hfx /dev/shm/runs   # Coder4 SFT checkpoint in /dev/shm, Coder4d on disk (disk at 99%)
# ---- 1. tasks: 20,000 for the teacher (completion-format modules), 12,000 for on-policy DPO; disjoint, all unseen by Coder2 ----
[ -s $Z/dpo.jsonl ] || python3 $L/code/build_code6.py $Z 20000 12000 >> $LG
# ---- 2. completion-format distillation: teacher writes docstring'd functions, the unit tests decide ----
if [ ! -s $Z/distill.out.jsonl ]; then
  ( cd $G; env TEACHER=$T NOMM=0 UTIL=0.88 MAXSEQS=1024 MAXTOK=1536 INFLIGHT=4096 SHARD=0 NSHARD=1 $TQ gen_chat.py $Z/distill.jsonl $Z/distill.out.jsonl > $Z/distill.out.log 2>&1 )
  grep -a GENCHAT_DONE $Z/distill.out.log | tail -1 | cut -c1-300 >> $LG
fi
[ -s $Z/docs.jsonl ] || $CPU $VP $L/code/verify_code6.py $Z/distill.out.jsonl $Z/docs.jsonl 2>&1 | grep CODE6_VERIFY >> $LG
[ -s $D/replay_v6.u32 ] || $PY $L/code/make_replay_v6.py $Z/docs.jsonl $D/replay_v6.u32 >> $LG
# ---- 3. Coder4 = Coder2 + continued SFT: maths / format retention + the verified completion code in the replay stream ----
n=coder4_x24q; cd $RC
CSPEC="$M/v8_n5_gsm.clean.jsonl=0.5,$M/v8_n5_math.clean.jsonl=0.5,$M/v2_canto_mathcode.clean.jsonl=0.5,$M/v4_canto_rlvr.noleak.jsonl=0.5,$M/v5_distill_if_follow.sel.jsonl=0.2,$M/v6_n3_mt.clean.jsonl=0.05"
if [ -z "$(ls /dev/shm/runs/$n/step_*.pt 2>/dev/null)" ]; then
  [ -n "$(ls $D/pack_coder4 2>/dev/null)" ] || $PY pack_sft.py --kind saga7b --spec "$CSPEC" --out $D/pack_coder4 --replay $D/replay_v6.u32 --replay-share 0.5 --seq 4096 | grep -E "PACKED|SRC" >> $LG
  CR=$(grep 'PACKED .*pack_coder4 ' $LG | tail -1 | grep -o '"rows": [0-9]*' | grep -o '[0-9]*'); CS=$(( CR / 64 )); say "pack coder4: $CR rows -> $CS steps"
  $PY train_chat.py --kind saga7b --init $S/runs/coder2_x24q/step_000170.pt --data $D/pack_coder4 --out /dev/shm/runs/$n --steps $CS \
    --micro 4 --accum 16 --lr 3e-5 --emb-lr 3e-5 --warmup 10 --save-every $CS --val-every $(( CS / 2 )) > $S/logs/$n.log 2>&1
fi
ck4=$(ls -t /dev/shm/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ck4" ] || { say "Coder4 SFT FAIL: $(tail -3 $S/logs/$n.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$n trained: $(grep val_loss $S/logs/$n.log | tail -1 | cut -c1-120)"
EVAL_A $n $ck4; EVAL_B $n; GSMC $n
# ---- 4. large-scale on-policy code DPO from Coder4: 12,000 unseen tasks x 6 samples, unit tests decide ----
Y=$Z/dpo_s; mkdir -p $Y; cd $RC
if [ ! -s $Y/samples.jsonl ]; then
  for k in 0 1 2; do
    PYTHONPATH=$S/vplug $VP $L/code/sample_dpo3m.py /dev/shm/hfx/$n $Z/dpo.jsonl $Y/samples.s$k.jsonl --n 6 --util 0.28 --shard $k/3 > $Y/sample.s$k.log 2>&1 &
    until grep -aq "Processed prompts" $Y/sample.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
  done
  wait; cat $Y/samples.s0.jsonl $Y/samples.s1.jsonl $Y/samples.s2.jsonl > $Y/samples.jsonl
fi
[ -s $Y/pairs_mc.jsonl ] || $CPU $VP $L/code/judge_dpo3m.py $Y/samples.jsonl $Y/pairs_mc.jsonl 2>&1 | grep DPO3M_PAIRS >> $LG
cd $RC; [ -s $Y/loop.jsonl ] || PYTHONPATH=$S/vplug $VP greedy_loop_pairs.py /dev/shm/hfx/$n $Y/loop.jsonl $M/v6_n3_ifhard.clean.jsonl $M/v5_distill_if_follow.sel.jsonl --max 1000 >> $LG 2>&1
python3 - $Y <<'PYM' >> $LG
import json, random, sys
from collections import Counter
Y = sys.argv[1]; R = random.Random(28); rd = lambda f: [l for l in open(f"{Y}/{f}")]
rows = rd("pairs_mc.jsonl") + rd("loop.jsonl"); R.shuffle(rows); open(f"{Y}/pairs.jsonl", "w").writelines(rows)
print("PAIRS_CODER4D", len(rows), dict(Counter(json.loads(l).get("src") for l in rows)))
PYM
m=coder4d_x24q; cd $RC
[ -n "$(ls $S/runs/$m/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ck4 --pairs $Y/pairs.jsonl --out $S/runs/$m --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$m.log 2>&1
ckm=$(ls -t $S/runs/$m/step_*.pt 2>/dev/null | head -1); [ -n "$ckm" ] || { say "Coder4 DPO FAIL: $(tail -3 $S/logs/$m.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$m trained: $(grep '"step"' $S/logs/$m.log | tail -1 | cut -c1-200)"
EVAL_A $m $ckm; EVAL_B $m; GSMC $m
say CODEUP_DONE
