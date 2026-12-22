mkdir -p /dev/shm/hfx /dev/shm/runs /dev/shm/prune
# room in /dev/shm: drop the HF exports (regenerable caches) of the soups / coder3 already evaluated; the soup weights stay
for h in coder3_x24q g_dpo3m_chat2_0.5 g_dpo3m_chat3_0.5 g_dpo3m6_chat3_4 g3_dpo3m_chat2_chat3 g_coder2_F3_0.5; do rm -rf /dev/shm/hfx/$h; done
say "freed soup HF exports in /dev/shm: $(df -h /dev/shm | tail -1)"
P=$D/prune; mkdir -p $P
# ---- 0. wait for SFT v5 (the pruning base: prune at the SFT stage, recover with SFT, then redo the two DPO steps) ----
until [ -n "$(ls $S/runs/sft5_x24q/step_*.pt 2>/dev/null)" ] && grep -q "sft5_x24q trained" $L/logs/chatv5.log 2>/dev/null; do sleep 30; done
ck5=$(ls -t $S/runs/sft5_x24q/step_*.pt | head -1)
# ---- 1. calibration on the SFT v5 validation rows (1.1M tokens: chat, maths, knowledge, replay) ----
if [ ! -s $P/calib_sft5.json ]; then
  cd $RC; [ -s /dev/shm/hfx/sft5_x24q/config.json ] || CUDA_VISIBLE_DEVICES= $PY export_small.py saga7b $ck5 /dev/shm/hfx/sft5_x24q > $P/export_sft5.log 2>&1
  cd $RC; $VP $L/code/calib_experts.py /dev/shm/hfx/sft5_x24q $D/pack_v5_val $P/calib_sft5.json --rows 270 2>&1 | grep -E "CALIB" | tail -3 >> $LG
fi
grep -q CALIB_DONE $LG || { say "calibration FAIL"; exit 1; }
until grep -q EXPMAP_DONE $L/logs/expmap.log 2>/dev/null; do sleep 30; done      # GPU: Chat v5, the code push, then the expert map
# ---- 2. per level: prune -> recovery SFT -> the chat1 + chat2 DPO steps -> evaluation ----
for N in 32 24 36; do
  export EPODE_SAGA_CFG=kf7b65_e${N}_cfg.json
  pk=/dev/shm/prune/sft5_e$N.pt
  [ -s $pk ] || CUDA_VISIBLE_DEVICES= taskset -c 86-171 $PY $L/code/prune_experts.py $ck5 $P/calib_sft5.json $N $pk $P/expmap_sft5.json 2>&1 | grep PRUNED >> $LG
  r=sft5e${N}_x24q; cd $RC
  [ -n "$(ls /dev/shm/runs/$r/step_*.pt 2>/dev/null)" ] || $PY train_chat.py --kind saga7b --init $pk --data $D/pack_v5 --out /dev/shm/runs/$r --steps 150 \
    --micro 4 --accum 16 --lr 5e-5 --emb-lr 5e-5 --warmup 10 --save-every 150 --val-every 75 > $S/logs/$r.log 2>&1
  ckr=$(ls -t /dev/shm/runs/$r/step_*.pt 2>/dev/null | head -1); [ -n "$ckr" ] || { say "recovery e$N FAIL: $(tail -3 $S/logs/$r.log | tr '\n' ' ' | cut -c1-200)"; continue; }
  say "e$N recovered: $(grep val_loss $S/logs/$r.log | tail -1 | cut -c1-100)"
  a=chat5e${N}a_x24q
  [ -n "$(ls /dev/shm/runs/$a/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $ckr --pairs $D/dpo/v4if/pairs_chat.jsonl --out /dev/shm/runs/$a --loss apo_zero \
    --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$a.log 2>&1
  cka=$(ls -t /dev/shm/runs/$a/step_*.pt 2>/dev/null | head -1); [ -n "$cka" ] || { say "DPO1 e$N FAIL"; continue; }
  c=chat5e${N}_x24q
  [ -n "$(ls /dev/shm/runs/$c/step_*.pt 2>/dev/null)" ] || $PY train_dpo.py --kind saga7b --init $cka --pairs $D/dpo/chat5/pairs.jsonl --out /dev/shm/runs/$c --loss apo_zero \
    --beta 0.2 --sft-w 0.5 --ul-w 0.5 --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$c.log 2>&1
  ckc=$(ls -t /dev/shm/runs/$c/step_*.pt 2>/dev/null | head -1); [ -n "$ckc" ] || { say "DPO2 e$N FAIL"; continue; }
  say "$c trained ($N experts / layer)"
  EVAL_A $c $ckc; EVAL_B $c; GSMC $c
  cd $RC; CHAT_SEED=1234 PYTHONPATH=$S/vplug $VP chat_eval_s.py gen ${c}__s1234 /dev/shm/hfx/$c --epode saga7b --util 0.5 2>&1 | grep CHAT_GEN >> $LG
  /opt/vllm-q38b-venv/bin/python chat_eval.py score ${c}__s1234 --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
  # pod M disk is at 98%: keep the recovered SFT and the final chat model of each level in /dev/shm; drop only what is
  # regenerable from them (the sliced checkpoint, the DPO-1 intermediate, the HF export used by the evaluation)
  say "kept /dev/shm/runs/$r and /dev/shm/runs/$c"
  rm -rf $pk /dev/shm/runs/$a /dev/shm/hfx/$c
  unset EPODE_SAGA_CFG
done
say PRUNE_DONE
