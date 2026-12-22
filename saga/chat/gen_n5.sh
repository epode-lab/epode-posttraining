#!/bin/bash
# N5: concise-style maths distillation (2026-11-28. Diagnosis: v3m+ (trained on N4's verified maths)
# scored LOWER on chat-mode GSM8K (66.0 vs F3 70.9): N4's teacher answers are long LaTeX write-ups (median 391 tokens vs 177) and the
# 7B makes arithmetic slips inside them (16 - 3 - 4 = 12). User lesson: strong teacher + program checks + CONCISE style. Same 59,469
# N4 problems, teacher prompt asking for short plain-text steps (one calculation per line, no LaTeX / headings / bold), final
# \boxed answer; checked with Math-Verify (verify_n4.py, OUTPFX=v8_n5), decontaminated. Two engines as N4. Writes N5_DONE.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0 VLLM_TUNED_CONFIG_FOLDER=/opt/saga_loop/vllm_tuned
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; PT=/opt/omni-tide-20261102/.venv/bin/python; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; N=$DI/n5; LOG=/opt/saga_loop/logs/gen_n5.log; M=/opt/saga_chat/data/mix; RC=/opt/keyframe-v12-20261106/runs17/chat
T=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4; say() { echo "$(date -u +%T) N5 $*" >> $LOG; }
mkdir -p $N; cd $DI
python3 - <<'PY'
import json
P = ("Solve the problem with short, clear reasoning in plain text. Write one step per line; each step is a single calculation "
     "or fact, e.g. \"16 - 3 - 4 = 9 eggs are left.\" No LaTeX, no headings, no bold text, and do not restate the problem. "
     "Double-check the arithmetic. Finish with one final line exactly of the form: The answer is \\boxed{N}.\n\nProblem: ")
n = 0
with open('/opt/saga_loop/distill/n5/in.jsonl', 'w') as fo:
    for l in open('/opt/saga_loop/distill/n4/in.jsonl'):
        r = json.loads(l)
        if r['kind'] not in ('gsm', 'math'): continue
        r['id'] = r['id'].replace('n4', 'n5'); r['messages'] = [dict(role='user', content=P + r['q'])]
        fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('N5_PROMPTS', n)
PY
say "prompts: $(wc -l < $N/in.jsonl) (concise style)"
pids=()
for k in 0 1; do
  P=("0-42,172-214" "43-85,215-257")
  env TEACHER=$T NOMM=0 UTIL=0.42 MAXSEQS=1024 MAXTOK=1536 INFLIGHT=4096 SHARD=$k NSHARD=2 taskset -c ${P[$k]} $V gen_chat.py $N/in.jsonl $N/out.jsonl > $N/out.s$k.log 2>&1 &
  pids+=($!); until grep -aq "^GENCHAT [0-9]" $N/out.s$k.log || ! kill -0 $! 2>/dev/null; do sleep 10; done
done
for p in "${pids[@]}"; do wait $p; done
for k in 0 1; do grep -a "^GENCHAT_DONE" $N/out.s$k.log >> $LOG; done
cat $N/out.jsonl.s0 $N/out.jsonl.s1 > $N/out.jsonl
OUTPFX=v8_n5 $CPU $VV $DI/verify_n4.py $N/out.jsonl >> $LOG 2>&1
python3 - >> $LOG <<'PY'
import json
for k in ('gsm', 'math'):
    L = [len(json.loads(l)['messages'][-1]['content']) for l in open(f'/opt/saga_chat/data/mix/v8_n5_{k}.jsonl')]
    L.sort(); print('N5_STYLE', k, 'rows', len(L), 'median_chars', L[len(L) // 2] if L else 0)
PY
cd $RC; for k in gsm math; do $CPU $PT decon_chat.py check $M/v8_n5_$k.jsonl $M/v8_n5_$k.clean.jsonl 2>&1 | tail -1 >> $LOG; done
say N5_DONE
