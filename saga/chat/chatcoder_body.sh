VP=/opt/vllm-venv/bin/python; CPU="taskset -c 86-171,258-343"; J=/opt/saga_loop/dl/qwen38_27b_fp8
CHATEVAL() {   # chat suites (MT-Bench 80 two-turn, empathy, rewrite): absolute 1-10 score + pairwise vs $2 (judge Qwen3.8-27B FP8)
  local n=$1 ref=$2; cd $RC
  PYTHONPATH=$S/vplug:$PYTHONPATH $VP chat_eval.py gen $n $S/hfx/$n --epode saga7b --util 0.5 >> $LG 2>&1
  $VP chat_eval.py score $n --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
  [ -n "$ref" ] && $VP chat_eval.py judge $n $ref --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-600 >> $LG
}
B=sft4_x24q; ck4=$(ls -t $S/runs/$B/step_*.pt | head -1); X=$D/dpo/v4if
# ---------------- 0. the SFT v4 samples (started by v4.sh; v4.sh itself was stopped after the plan changed to two models) -----
while pgrep -f "sample_dpo3m.py $S/hfx/$B" > /dev/null; do sleep 30; done
[ -s $X/samples.jsonl ] || cat $X/samples.s0.jsonl $X/samples.s1.jsonl $X/samples.s2.jsonl > $X/samples.jsonl
say "samples: $(wc -l < $X/samples.jsonl) prompts"
python3 - $X <<'PYS'
import json, sys
X = sys.argv[1]; a = open(f'{X}/samples_mc.jsonl', 'w'); b = open(f'{X}/samples_if.jsonl', 'w')
for l in open(f'{X}/samples.jsonl'): (a if json.loads(l)['kind'] in ('math', 'code') else b).write(l)
PYS
cd $RC   # greedy-loop pairs first: they need the GPU (vLLM) before the Coder SFT takes it
[ -s $X/loop.jsonl ] || PYTHONPATH=$S/vplug:$PYTHONPATH $VP greedy_loop_pairs.py $S/hfx/$B $X/loop.jsonl \
    $M/v6_n3_ifhard.clean.jsonl $M/v6_n3_iflang.clean.jsonl $M/v5_distill_if_follow.sel.jsonl --max 4000 >> $LG 2>&1
# ---------------- 1. Coder SFT from x24q (GPU) while the samples are judged (CPU) ----------------
# maths / code only: N5 concise verified maths, N1 + N4 code that passes its tests, KodCode solutions, Cantonese maths/code,
# RLVR rows; a small IF / chat slice so it still follows the chat format and stops; replay_v31 (pretraining text +
# completion-shaped Python functions) at 0.3 for knowledge and plain function completion (HumanEval)
FIX=$L/ckpt/x24q_tokfix_end.f16.pt; nc=coder1_x24q; cd $RC
CSPEC="$M/v8_n5_gsm.clean.jsonl=2,$M/v8_n5_math.clean.jsonl=2,$M/v7_n1code_pass.jsonl=1,$M/v7_n4_code.clean.jsonl=1,$M/v5_distill_code_sol.sel.jsonl=1,$M/v2_canto_mathcode.clean.jsonl=1,$M/v4_canto_rlvr.noleak.jsonl=1,$M/v5_distill_if_follow.sel.jsonl=0.3,$M/v6_n3_mt.clean.jsonl=0.1"
(
  if [ -z "$(ls $S/runs/$nc/step_*.pt 2>/dev/null)" ]; then
    [ -n "$(ls $D/pack_coder1 2>/dev/null)" ] || $PY pack_sft.py --kind saga7b --spec "$CSPEC" --out $D/pack_coder1 --replay $D/replay_v31.u32 --replay-share 0.3 --seq 4096 | grep -E "PACKED|SRC" >> $LG
    CR=$(grep 'PACKED .*pack_coder1 ' $LG | tail -1 | grep -o '"rows": [0-9]*' | grep -o '[0-9]*'); CS=$(( CR / 64 ))
    say "pack coder1: $CR rows -> $CS steps"
    $PY train_chat.py --kind saga7b --init $FIX --data $D/pack_coder1 --out $S/runs/$nc --steps $CS \
      --micro 4 --accum 16 --lr 1e-4 --emb-lr 1e-4 --warmup 20 --save-every $CS --val-every $(( CS / 4 )) > $S/logs/$nc.log 2>&1
  fi
) &
CODER_PID=$!
[ -s $X/pairs_mc.jsonl ] || $CPU $VP $L/code/judge_dpo3m.py $X/samples_mc.jsonl $X/pairs_mc.jsonl 2>&1 | grep DPO3M_PAIRS >> $LG
[ -s $X/pairs_if.jsonl ] || $CPU $VP $L/code/judge_if.py $X/samples_if.jsonl $X/pairs_if.jsonl 2>&1 | grep IF_PAIRS >> $LG
wait $CODER_PID
ckc=$(ls -t $S/runs/$nc/step_*.pt 2>/dev/null | head -1)
[ -n "$ckc" ] && say "$nc trained: $(grep val_loss $S/logs/$nc.log | tail -1 | cut -c1-120)" || say "Coder SFT FAIL: $(tail -3 $S/logs/$nc.log | tr '\n' ' ' | cut -c1-200)"
# ---------------- 2. Chat DPO from SFT v4: IF pairs (IFEval checkers) + anti-loop pairs, no maths / code ----------------
python3 - $X <<'PYM' >> $LG
import json, random, sys
from collections import Counter
X = sys.argv[1]; R = random.Random(28); rd = lambda f: [l for l in open(f'{X}/{f}')]
iff = rd('pairs_if.jsonl'); R.shuffle(iff); rows = iff[:10000] + rd('loop.jsonl'); R.shuffle(rows)
open(f'{X}/pairs_chat.jsonl', 'w').writelines(rows)
print('PAIRS_CHAT', len(rows), dict(Counter(json.loads(l).get('src') for l in rows)))
PYM
n=chat1_x24q; cd $RC
[ -n "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ck4 --pairs $X/pairs_chat.jsonl --out $S/runs/$n --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$n.log 2>&1
ckd=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1)
if [ -n "$ckd" ]; then say "$n trained: $(grep '"step"' $S/logs/$n.log | tail -1 | cut -c1-200)"; EVAL $n $ckd; say CHAT1_EVAL_DONE
else say "Chat DPO FAIL: $(tail -3 $S/logs/$n.log | tr '\n' ' ' | cut -c1-200)"; fi
# ---------------- 3. Coder: evaluate the SFT, then on-policy maths / code DPO from it ----------------
if [ -n "$ckc" ]; then
  EVAL $nc $ckc; say CODER1_EVAL_DONE
  Y=$D/dpo/coder1; mkdir -p $Y; [ -s $Y/prompts.jsonl ] || cp $X/prompts_mc.jsonl $Y/prompts.jsonl
  cd $RC
  if [ ! -s $Y/samples.jsonl ]; then
    for k in 0 1 2; do
      PYTHONPATH=$S/vplug:$PYTHONPATH $VP $L/code/sample_dpo3m.py $S/hfx/$nc $Y/prompts.jsonl $Y/samples.s$k.jsonl --n 6 --util 0.28 --shard $k/3 > $Y/sample.s$k.log 2>&1 &
      until grep -aq "Processed prompts" $Y/sample.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
    done
    wait; cat $Y/samples.s0.jsonl $Y/samples.s1.jsonl $Y/samples.s2.jsonl > $Y/samples.jsonl
  fi
  [ -s $Y/pairs_mc.jsonl ] || $CPU $VP $L/code/judge_dpo3m.py $Y/samples.jsonl $Y/pairs_mc.jsonl 2>&1 | grep DPO3M_PAIRS >> $LG
  [ -s $Y/loop.jsonl ] || PYTHONPATH=$S/vplug:$PYTHONPATH $VP greedy_loop_pairs.py $S/hfx/$nc $Y/loop.jsonl \
      $M/v6_n3_ifhard.clean.jsonl $M/v5_distill_if_follow.sel.jsonl --max 2000 >> $LG 2>&1
  python3 - $Y <<'PYM' >> $LG
import json, random, sys
from collections import Counter
Y = sys.argv[1]; R = random.Random(28); rd = lambda f: [l for l in open(f'{Y}/{f}')]
rows = rd('pairs_mc.jsonl') + rd('loop.jsonl'); R.shuffle(rows); open(f'{Y}/pairs.jsonl', 'w').writelines(rows)
print('PAIRS_CODER', len(rows), dict(Counter(json.loads(l).get('src') for l in rows)))
PYM
  m=coder1d_x24q; cd $RC
  [ -n "$(ls $S/runs/$m/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ckc --pairs $Y/pairs.jsonl --out $S/runs/$m --loss apo_zero \
    --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$m.log 2>&1
  ckm=$(ls -t $S/runs/$m/step_*.pt 2>/dev/null | head -1)
  [ -n "$ckm" ] && { say "$m trained: $(grep '"step"' $S/logs/$m.log | tail -1 | cut -c1-200)"; EVAL $m $ckm; say CODER1D_EVAL_DONE; } || say "Coder DPO FAIL"
fi
# ---------------- 4. chat suites for the chat candidates (needs the GPU quiet: judge model) ----------------
[ -n "$ckd" ] && { CHATEVAL dpo3m_x24q ""; CHATEVAL chat1_x24q dpo3m_x24q; }
say CHATCODER_DONE
