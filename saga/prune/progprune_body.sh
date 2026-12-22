# ===== progressive pruning with distillation (plan: multi-domain calibration, RAZOR / HOPE replaceability,
# layer-wise budget, progressive pruning, router distillation, selective expert distillation; judged on avg8 / MMLU) =====
# Replaces the one-shot 32 / 24 / 36 levels (one-shot 32 experts: avg8 70.95 -> 68.49, MMLU 54.20 -> 49.84, HE 31.1 -> 17.1;
# 150 SFT steps of recovery only).
# Base and teacher: Chat v5 (chat5_x24q, 44 experts / layer, 7.07B in the checkpoint count).
# Three steps of 88 removals each (mean live experts 40 -> 36 -> 32); each step: calib_razor.py on the current model (7 domains,
# RAZOR refill deviations, HOPE pairwise matrix, measured per-layer budget) -> masked checkpoint -> train_kd.py from the
# full Chat v5 (logit KL + layer-local MoE distillation on the teacher's hidden states) -> avg8 / MMLU.
# The last step gets the longest distillation and the full evaluation (IFEval, loops, GSM8K chat, HE / MBPP, MT-Bench seed 1234).
LG=$L/logs/progprune.log; say() { echo "$(date -u +%T) PP $*" >> $LG; }
unset EPODE_SAGA_CFG
TCH=$S/runs/chat5_x24q/step_000111.pt; Z=/dev/shm/pp; KP=/dev/shm/kdpack; mkdir -p $Z /dev/shm/runs /dev/shm/hfx
say "start (budget per layer now measured on held-out val rows)"
until grep -q "PRN stopped old loop" $L/logs/prune.log; do sleep 20; done
until [ -s $KP/meta.json ]; do sleep 20; done
say "kdpack: $(grep KDPACK $Z/kdpack.log | cut -c1-400)"
ck=$TCH; STEPS=(0 250 300 1100)   # middle steps shortened; the last step keeps the full distillation
for s in 1 2 3; do
  pc=$Z/s${s}_masked.pt; o=/dev/shm/runs/pp_s$s
  if [ -z "$(ls $o/step_*.pt 2>/dev/null)" ]; then
    # expert order per layer: RAZOR / HOPE on 7 domains; budget per layer: measured on held-out val rows (alloc_val.py, 2 rounds)
    [ -s $Z/s$s.json ] || ( cd $RC; $PY $L/code/calib_razor.py $ck $pc $Z/s$s.json --remove 88 --sens-rows 0 > $Z/calib_s$s.log 2>&1 )
    [ -s $Z/s$s.json ] || { say "calib s$s FAIL: $(grep -v Warn $Z/calib_s$s.log | tail -3 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
    [ -s $Z/s${s}_alloc.json ] || ( cd $RC; $PY $L/code/alloc_val.py $ck $Z/s$s.json $pc $Z/s${s}_alloc.json --remove 88 > $Z/alloc_s$s.log 2>&1 )
    [ -s $Z/s${s}_alloc.json ] || { say "alloc s$s FAIL: $(grep -v Warn $Z/alloc_s$s.log | tail -3 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
    say "s$s alloc: $(grep ALLOC_STEP $Z/alloc_s$s.log | cut -c1-500)"
    ( cd $RC; $PY $L/code/train_kd.py --init $pc --teacher $TCH --data $KP --out $o --steps ${STEPS[$s]} --save-every ${STEPS[$s]} --local-every 4 --teacher-compile > $S/logs/pp_s$s.log 2>&1 )
  fi
  ck=$(ls -t $o/step_*.pt 2>/dev/null | head -1); [ -n "$ck" ] || { say "KD s$s FAIL: $(grep -v Warn $S/logs/pp_s$s.log | tail -3 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
  say "s$s KD: $(grep val_chat $S/logs/pp_s$s.log | head -1 | cut -c1-120) -> $(grep val_chat $S/logs/pp_s$s.log | tail -1 | cut -c1-120)"
  rm -f $pc   # the masked starting point is regenerable (calib_razor.py is deterministic from the previous step)
  if [ $s -lt 3 ]; then
    mo=$S/eval/pp_s$s; mkdir -p $mo; ( cd $R; $PY $R/fast_mc.py --ckpt $ck --out $mo/mc.json --budget 65536 > $mo/mc.log 2>&1 )
    say "s$s mc: $(python3 -c "import json;m=json.load(open('$mo/mc.json'));print('avg8',m['avg8'],'mmlu',m['mmlu']['acc'],'mmlu_pro',m['leaderboard_mmlu_pro']['acc'])" 2>&1 | tail -1)"
  fi
done
n=pp_s3; EVAL_A $n $ck; EVAL_B $n; GSMC $n
cd $RC; CHAT_SEED=1234 PYTHONPATH=$S/vplug $VP chat_eval_s.py gen ${n}__s1234 /dev/shm/hfx/$n --epode saga7b --util 0.5 2>&1 | grep CHAT_GEN >> $LG
/opt/vllm-q38b-venv/bin/python chat_eval.py score ${n}__s1234 --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
say PP_DONE
