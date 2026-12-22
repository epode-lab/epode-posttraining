until grep -q MTNOISE2_DONE $L/logs/mtnoise.log 2>/dev/null; do sleep 30; done
mkdir -p /dev/shm/hfx /dev/shm/runs
# ---- 1. SFT v5: the SFT v4 mix without the KodCode code (v7_n1code_pass, v7_n4_code, code_sol), which cost ~8 HumanEval points ----
FIX=$L/ckpt/x24q_tokfix_end.f16.pt; n=sft5_x24q; cd $RC
SPEC="$M/v2_canto_rw_full.clean.jsonl=2,$M/v2_canto_if_full.clean.jsonl=2,$M/v2_canto_hon.clean.jsonl=2,$M/v2_canto_mathcode.clean.jsonl=1,$M/v3_canto_if3_new.clean.jsonl=2,$M/v3_canto_if3_long.clean.jsonl=2,$M/v4_canto_rlvr.noleak.jsonl=2,$M/mcq.clean.jsonl=1,$M/teacher_if.jsonl=2"
for t in if_follow sem_nli items_qa items_daily items_cs items_scimcq items_logic; do SPEC="$SPEC,$M/v5_distill_$t.sel.jsonl=1"; done
for f in v5_if_lang.clean v6_n3_ifhard.clean v6_n3_iflang.clean v6_n3_mt.clean; do SPEC="$SPEC,$M/$f.jsonl=1"; done
SPEC="$SPEC,$M/v8_n5_gsm.clean.jsonl=1.5,$M/v8_n5_math.clean.jsonl=1.5"
if [ -z "$(ls $S/runs/$n/step_*.pt 2>/dev/null)" ]; then
  [ -n "$(ls $D/pack_v5 2>/dev/null)" ] || $PY pack_sft.py --kind saga7b --spec "$SPEC" --out $D/pack_v5 --replay $D/replay_v31.u32 --replay-share 0.25 --seq 4096 | grep -E "PACKED|SRC" >> $LG
  ROWS=$(grep 'PACKED .*pack_v5 ' $LG | tail -1 | grep -o '"rows": [0-9]*' | grep -o '[0-9]*'); STEPS=$(( ROWS / 64 )); say "pack v5: $ROWS rows -> $STEPS steps"
  $PY train_chat.py --kind saga7b --init $FIX --data $D/pack_v5 --out $S/runs/$n --steps $STEPS \
    --micro 4 --accum 16 --lr 1e-4 --emb-lr 1e-4 --warmup 20 --save-every $STEPS --val-every $(( STEPS / 4 )) > $S/logs/$n.log 2>&1
fi
ck5=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ck5" ] || { say "SFT v5 FAIL: $(tail -3 $S/logs/$n.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$n trained: $(grep val_loss $S/logs/$n.log | tail -1 | cut -c1-120)"
# ---- 2. the chat1 recipe: IF pairs (IFEval checkers) + anti-loop pairs (the SFT v4 pairs; same data, close policy) ----
X=$D/dpo/v4if; a=chat5a_x24q
[ -n "$(ls /dev/shm/runs/$a/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ck5 --pairs $X/pairs_chat.jsonl --out /dev/shm/runs/$a --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$a.log 2>&1
cka=$(ls -t /dev/shm/runs/$a/step_*.pt 2>/dev/null | head -1); [ -n "$cka" ] || { say "chat5a DPO FAIL: $(tail -3 $S/logs/$a.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$a trained: $(grep '"step"' $S/logs/$a.log | tail -1 | cut -c1-160)"
# ---- 3. the chat2 recipe: chat-quality pairs (round 1) + 2,500 IF + anti-loop ----
c=chat5_x24q
[ -n "$(ls $S/runs/$c/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $cka --pairs $D/dpo/chat5/pairs.jsonl --out $S/runs/$c --loss apo_zero \
  --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$c.log 2>&1
ckc=$(ls -t $S/runs/$c/step_*.pt 2>/dev/null | head -1); [ -n "$ckc" ] || { say "chat5 DPO FAIL: $(tail -3 $S/logs/$c.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "$c trained: $(grep '"step"' $S/logs/$c.log | tail -1 | cut -c1-160)"
# ---- 4. evaluation: the full row, chat GSM8K, chat suites over 3 seeds, pairwise vs chat2 and DPO v3m ----
EVAL_A $c $ckc; EVAL_B $c; GSMC $c
cd $RC
for s in 1234 2 3; do
  CHAT_SEED=$s PYTHONPATH=$S/vplug $VP chat_eval_s.py gen ${c}__s$s /dev/shm/hfx/$c --epode saga7b --util 0.5 2>&1 | grep CHAT_GEN >> $LG
  /opt/vllm-q38b-venv/bin/python chat_eval.py score ${c}__s$s --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
done
/opt/vllm-q38b-venv/bin/python chat_eval.py judge ${c}__s1234 chat2_x24q --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-800 >> $LG
/opt/vllm-q38b-venv/bin/python chat_eval.py judge ${c}__s1234 dpo3m_x24q --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-800 >> $LG
say CHATV5_DONE
