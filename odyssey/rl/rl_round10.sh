#!/bin/bash
# rl_round10.sh (H200, 2026-12-16 09:55 UTC): RL round 3, the planned upgrade. Takes over from round 9 (its
# script is stopped while arm R trains; arm U is postponed).
#  1. finish arm R of round 9: standard eval, held-out reasoning accuracy, Chinese punctuation probe; its checkpoint and export are
#     deleted afterwards (proxy run, results kept).
#  2. on-policy sampling from the RL model H (evals/rlH/model.pt) with verified rewards: function-writing tasks written for this stage
#     (fn_tasks.py), MBPP train, MATH train, GSM8K train, new MetaMath problems; at most 105 minutes.
#  3. rows_r3: 6,400 rows, five answer formats, merged with the 2026-12-15 samples; the program-verified reasoning corpus enters at
#     20 % of these rows only if arm R shows that it is learnt (held-out accuracy >= 0.5) and costs nothing (mean >= Hc mean - 0.3).
#  4. run J: from the single checkpoint 33500, 100 FULL steps (1,024 rows = 4.19M tokens, the normal batch: runs with 32 and 256 rows
#     per step lost BoolQ and HumanEval even without RL rows), one row in 16 from rows_r3, LR 4e-4 falling to 4e-5. About 2.7 hours.
#  5. evaluate J; merge it into the best model: mixJ35 / mixJ50 = (1 - a) * ramp_steep + a * J; evaluate both; avg8 for all.
# Deletions (logged in DELETION_LOG.txt): R's checkpoint and export after its evals; the 100-step anneal checkpoint of this morning
# (evaluated as anneal33600) to make room for J. Log rl/round10.log
set -u; K=/opt/h200_run; L=$K/rl/round10.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }; PY=/opt/omni-tide-20261102/.venv/bin/python; B=/opt/newdata/build_20261216
gpu_free(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_gpu(){ until gpu_free; do sleep 10; done; sleep 5; until gpu_free; do sleep 10; done; }
del(){ f=$1; why=$2; if [ -f "$f" ]; then s=$(du -h "$f" | cut -f1); rm -f "$f" && echo "$(date -u +%FT%TZ) deleted $f ($s): $why" >> $K/DELETION_LOG.txt; fi; }
ev(){ ( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh CUDA_VISIBLE_DEVICES=0 HF_ALLOW_CODE_EVAL=1; "$@" ); }
rge(){ name=$1; f=$2; wait_gpu; mkdir -p $K/evals/$name; ev $PY $B/reason_gen/rg_eval.py $f /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $B/rg_v2/heldout.jsonl $K/evals/$name/rg_eval.json > $K/evals/$name/rg_eval.log 2>&1
  say "rg_eval $name: $(grep -h '^RGEVAL' $K/evals/$name/rg_eval.log | cut -c1-420)"; }
zhp(){ name=$1; f=$2; wait_gpu; ev $PY $K/rl/zh_punct_probe.py $f /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $K/evals/zhprobe/$name.json > $K/evals/zhprobe/$name.log 2>&1
  say "zhprobe $name: $(grep -h '^NEXT bare\|^GEN bare' $K/evals/zhprobe/$name.log | cut -c1-200 | tr '\n' ' ')"; }
passk(){ name=$1; f=$2; wait_gpu; ( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh HF_ALLOW_CODE_EVAL=1 CUDA_VISIBLE_DEVICES=0 PK_K=8 PK_ROWS=512
    $PY /opt/uh_results_live/opt_uh/bench/passk.py $f /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $K/evals/$name/passk8.json > $K/evals/$name/passk8.log 2>&1 )
  say "passk8 $name: $(grep -h '^PASSK ' $K/evals/$name/passk8.log | cut -c1-330 | tr '\n' ' ')"; }
avg8(){ $PY -I - "$@" >> $L 2>&1 <<'P'
import json, glob, sys
A8 = [("hellaswag", "acc_norm,none"), ("arc_easy", "acc_norm,none"), ("arc_challenge", "acc_norm,none"), ("piqa", "acc_norm,none"), ("openbookqa", "acc_norm,none"), ("sciq", "acc_norm,none"), ("winogrande", "acc,none"), ("boolq", "acc,none")]
for n in sys.argv[1:]:
    m = {}
    for f in glob.glob(f"/opt/h200_run/evals/{n}/**/*.json", recursive=True):
        try: d = json.load(open(f))
        except Exception: continue
        for t, v in (d.get("results") or {}).items():
            if isinstance(v, dict): m[t] = v
    v = [m.get(t, {}).get(k) for t, k in A8]
    if None in v: print("AVG8", n, "incomplete"); continue
    v = [x * 100 if x <= 1 else x for x in v]; print(f"AVG8 {n:18s} {sum(v) / 8:.2f}")
P
}
say "round 10 starts (waits for arm R of round 9)"
# ---- 1. arm R ----
wait_gpu; ck=$K/r33500_rl_h200_R/step_0033600.pt; say "run R: $(grep -a step_audit $K/r33500_rl_h200_R/log.jsonl | tail -1 | cut -c40-110)"; RG_OK=0
if [ -s $ck ]; then
  W=3 bash $K/eval_h200.sh rlR $ck; say "eval rlR: $(tail -1 $K/evals/SUMMARY.log | cut -c1-200)"; $PY $K/cmp_evals.py single33500 rlHc rlH rlR >> $L 2>&1
  rge rlR $K/evals/rlR/model.pt; zhp rlR $K/evals/rlR/model.pt; avg8 single33500 rlHc rlH rlR
  RG_OK=$($PY -I - <<'P'
import json, re
try:
    acc = json.load(open("/opt/h200_run/evals/rlR/rg_eval.json"))["overall"]; t = open("/opt/h200_run/rl/round10.log").read()
    mr = float(re.findall(r"rlR: \d+ metrics, mean of shared ([0-9.]+)", t)[-1]); mc = float(re.findall(r"rlHc: \d+ metrics, mean of shared ([0-9.]+)", t)[-1])
    print(int(acc >= 0.5 and mr >= mc - 0.3))
except Exception: print(0)
P
)
  say "reasoning corpus in rows_r3: $RG_OK (1 = held-out accuracy >= 0.5 and mean >= Hc mean - 0.3)"
  if [ -s $K/evals/rlR/model.pt ]; then del $ck "proxy arm R of round 9, evaluated; reason: disk"; del $K/evals/rlR/model.pt "eval export of proxy arm R, all its evals are done (json kept)"; fi
else say "arm R left no checkpoint: $(tail -2 $K/rl/runR.out | cut -c1-300)"; fi
# ---- 2. sampling ----
wait_gpu; S=$K/rl/samples_r3; mkdir -p $S
( source /opt/flag_eval/fast_env.sh; export HF_HOME=/opt/hf_home_uh TRANSFORMERS_CACHE=/opt/hf_home_uh HF_DATASETS_CACHE=/opt/hf_home_uh/ds HF_ALLOW_CODE_EVAL=1 CUDA_VISIBLE_DEVICES=0
  export RL_TASKS=synth_fn,mbpp_train,math_train,gsm8k_train,metamath RL_K_SYNTH_FN=8 RL_N_SYNTH_FN=2000 RL_K_MBPP_TRAIN=32 RL_K_MATH_TRAIN=6 RL_N_MATH_TRAIN=3000 RL_K_GSM8K_TRAIN=8 RL_K_METAMATH=6 RL_N_METAMATH=6000 RL_SKIP_METAMATH=9300 RL_ROWS=512 RL_STOP_AT=$(( $(date +%s) + 6300 ))
  $PY $K/rl/rl_sample3.py $K/evals/rlH/model.pt /opt/flag_eval/full_C.json /opt/fd1t/tok/bpe65536_r1.json $S > $S/sample.log 2>&1 )
say "sampling: $(grep -h '^RLSAMPLE' $S/sample.log | cut -c1-230 | tr '\n' ' ')"
# ---- 3. rows ----
EX=""; [ "$RG_OK" = 1 ] && EX="$B/rg_v2/train.jsonl:0.20"
RL_EXTRA="$EX" taskset -c 12-15 $PY $K/rl/rl_build_rows3.py $K/rl/rows_r3 6400 /opt/uh_results_live/opt_uh/bench/rl $S >> $L 2>&1
[ -s $K/rl/rows_r3/rows.u16 ] || { say "rows_r3 missing: stop"; exit 1; }
# ---- 4. run J ----
del $K/r33500_anneal_h200/step_0033600.pt "100-step anneal test of this morning, evaluated as anneal33600 (json kept); reason: room for run J"
wait_gpu
SRC_CK=$K/ckpt/step_0033500.pt MODE=rl RL_TAG=J RL_ROWS=$K/rl/rows_r3/rows.u16 RL_EVERY=16 RL_STEPS=100 RL_ACCUM=256 RL_LR=4e-4 bash $K/run_rl.sh > $K/rl/runJ.out 2>&1
say "run J (100 full steps, one row in 16 from rows_r3, LR 4e-4) rc=$? $(grep -a step_audit $K/r33500_rl_h200_J/log.jsonl | tail -1 | cut -c40-110)"
wait_gpu; ck=$K/r33500_rl_h200_J/step_0033600.pt
[ -s $ck ] || { say "run J left no checkpoint: $(tail -3 $K/rl/runJ.out | cut -c1-400)"; exit 1; }
# ---- 5. evaluate, merge ----
W=3 bash $K/eval_h200.sh rlJ $ck; say "eval rlJ: $(tail -1 $K/evals/SUMMARY.log | cut -c1-200)"; $PY $K/cmp_evals.py single33500 rlHc rlH rlJ >> $L 2>&1
for a in 35 50; do
  taskset -c 8-15 /opt/te-venv/bin/python $K/rl/mix_export.py $K/merges/ramp_steep.pt $K/evals/rlJ/model.pt 0.$a $K/merges/mixJ$a.pt >> $L 2>&1 || { say "mixJ$a build failed"; continue; }
  wait_gpu; W=3 bash $K/eval_h200.sh mixJ$a $K/merges/mixJ$a.pt; say "eval mixJ$a: $(tail -1 $K/evals/SUMMARY.log | cut -c1-200)"
done
$PY $K/cmp_evals.py ramp_steep_33500 mixH35 mixJ35 mixJ50 >> $L 2>&1; avg8 ramp_steep_33500 mixH35 mixJ35 mixJ50 single33500 rlH rlJ
passk rlJ $K/evals/rlJ/model.pt; rge rlJ $K/evals/rlJ/model.pt; passk mixJ35 $K/merges/mixJ35.pt
say ROUND10_DONE
