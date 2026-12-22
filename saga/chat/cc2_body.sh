VP=/opt/vllm-venv/bin/python; CPU="taskset -c 86-171,258-343"; J=/opt/saga_loop/dl/qwen38_27b_fp8
EVAL_A() {   # export + MC / code / maths (background) + IFEval (vLLM; retried once if its engine hits the profiling assertion)
  local n=$1 ck=$2 o=$S/eval/$1; mkdir -p $o; rm -rf $S/hfx/$n; cd $RC; $PY export_small.py saga7b $ck $S/hfx/$n > $o/export.log 2>&1
  ( cd $R; $PY $R/fast_mc.py --ckpt $ck --out $o/mc.json --budget 65536 > $o/mc.log 2>&1 ) &
  ( cd $R; EPODE_EOS=0,9 EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $ck --out $o/genA --mem-frac 0.10 \
      --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $o/genA.log 2>&1 < /dev/null ) &
  for try in 1 2; do
    VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP -m lm_eval --model vllm \
      --model_args "pretrained=$S/hfx/$n,dtype=bfloat16,gpu_memory_utilization=0.16,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN,enforce_eager=True" \
      --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $o/ifeval > $o/ifeval.log 2>&1
    [ -n "$(ls $o/ifeval/*/results_*.json 2>/dev/null)" ] && break; sleep 60
  done
  wait
}
EVAL_B() {   # loops / stop / the eval row
  local n=$1 o=$S/eval/$1
  say "loops $n: $(python3 $S/loopcat.py "$o/ifeval/*/samples_ifeval*.jsonl" | head -1)"
  say "stop $n: $(cd $S/eval && $PY $L/code/endstat.py $n 2>&1 | tail -1)"
  $PY - $o $n <<'PYR' >> $S/eval/rows.jsonl
import glob, json, os, sys
o, n = sys.argv[1:3]; row = {'name': n}
if os.path.exists(f'{o}/mc.json'):
    m = json.load(open(f'{o}/mc.json')); row.update(avg8=m.get('avg8'), mmlu=m['mmlu']['acc'], mmlu_pro=m['leaderboard_mmlu_pro']['acc'])
for t, k, nm in (('gsm8k_cot', 'exact_match,strict-match', 'gsm8k'), ('humaneval', 'pass@1,create_test', 'humaneval'),
                 ('humaneval_plus', 'pass@1,create_test', 'humaneval_plus'), ('mbpp', 'pass_at_1,none', 'mbpp'), ('mbpp_plus', 'pass_at_1,none', 'mbpp_plus')):
    p = f'{o}/genA/{t}.json'
    if os.path.exists(p): row[nm] = round(100 * json.load(open(p))['results'][t][k], 2)
f = sorted(glob.glob(f'{o}/ifeval/**/results_*.json', recursive=True))
if f:
    r = json.load(open(f[-1]))['results']['ifeval']
    row.update({k.split(',')[0]: round(100 * v, 2) for k, v in r.items() if k.endswith(',none') and 'stderr' not in k})
print(json.dumps(row))
PYR
  say "row $(tail -1 $S/eval/rows.jsonl)"
}
GSMC() {   # chat-mode GSM8K (gsm_chat.py, util 0.4)
  cd $RC; HF_HOME=/opt/hf17 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_MOE_FP16=0 PYTHONPATH=$S/vplug:$R:$RC \
    $VP $L/code/gsm_chat.py $1 $S/hfx/$1 2>&1 | grep GSM_CHAT >> $LG
}
CHATEVAL() {   # chat suites (MT-Bench 80 two-turn, empathy, rewrite): absolute 1-10 score + pairwise vs $2 (judge Qwen3.8-27B FP8)
  local n=$1 ref=$2; cd $RC
  PYTHONPATH=$S/vplug:$PYTHONPATH $VP chat_eval.py gen $n $S/hfx/$n --epode saga7b --util 0.5 >> $LG 2>&1
  $VP chat_eval.py score $n --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
  [ -n "$ref" ] && $VP chat_eval.py judge $n $ref --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-600 >> $LG
}
Y=$D/dpo/coder1; nc=coder1_x24q; ckc=$S/runs/$nc/step_000421.pt
# ---- 1. finish the Chat eval chatcoder.sh started (its fast_mc / fulleval keep running after that script was stopped) ----
while pgrep -f "runs/chat1_x24q/step" > /dev/null; do sleep 20; done
EVAL_B chat1_x24q
# ---- 2. Coder eval, next to the early Coder DPO samplers (2 x util 0.22) ----
EVAL_A $nc $ckc; EVAL_B $nc
# ---- 3. chat-mode GSM8K for both once the samplers are done (util 0.4 does not fit next to them) ----
while pgrep -f "sample_dpo3m.py $S/hfx/coder1_x24q_s" > /dev/null; do sleep 30; done
GSMC chat1_x24q; GSMC $nc; say CHAT1_CODER1_EVAL_DONE
# ---- 4. Coder DPO: maths / code pairs from the Coder's own samples + anti-loop pairs ----
[ -s $Y/samples.jsonl ] || { grep -q DPO3M_SAMPLED $Y/sample.s0.log && grep -q DPO3M_SAMPLED $Y/sample.s1.log && cat $Y/samples.s0.jsonl $Y/samples.s1.jsonl > $Y/samples.jsonl; }
[ -s $Y/samples.jsonl ] || { say "coder samples missing"; exit 1; }
[ -s $Y/pairs_mc.jsonl ] || $CPU $VP $L/code/judge_dpo3m.py $Y/samples.jsonl $Y/pairs_mc.jsonl 2>&1 | grep DPO3M_PAIRS >> $LG
cd $RC; [ -s $Y/loop.jsonl ] || PYTHONPATH=$S/vplug:$PYTHONPATH $VP greedy_loop_pairs.py $S/hfx/$nc $Y/loop.jsonl \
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
if [ -n "$ckm" ]; then say "$m trained: $(grep '"step"' $S/logs/$m.log | tail -1 | cut -c1-200)"; EVAL_A $m $ckm; EVAL_B $m; GSMC $m; say CODER1D_EVAL_DONE
else say "Coder DPO FAIL: $(tail -3 $S/logs/$m.log | tr '\n' ' ' | cut -c1-200)"; fi
# ---- 5. chat suites (judge model needs the GPU quiet) ----
CHATEVAL dpo3m_x24q ""; CHATEVAL chat1_x24q dpo3m_x24q
say CC2_DONE
