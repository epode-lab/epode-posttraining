#!/bin/bash
# canto_stage1.sh (B300): Canto 3.3B, continuing from the released Canto-Instruct.
#   1 baseline evaluations of Canto-Instruct and Canto-Base   2 Canto-style teacher answers for ~70K prompts
#   3 keep only finished answers and math answers that match the gold answer   4 Canto-Instruct answers the same prompts (greedy);
#   every answer is flagged (wrong / long / loop / nostop)   5 preference pairs from the flagged answers
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
W=weights/Canto-3.3B-Instruct; mkdir -p data/teacher_canto
while pgrep -f "code/sft_train.py configs/note_sft_010" > /dev/null; do sleep 20; done
ev(){ d=$1; n=$2; $PY code/chat_eval.py /opt/posttrain_v1/$d evals/chat_$n.json > evals/chat_$n.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/$d $n; }
( ev $W canto_instruct_released & ev weights/Canto-3.3B-Base canto_base & wait
  $PY code/summarize_evals.py canto_base canto_instruct_released > evals/TABLE_canto_baseline.md 2>&1; say "canto: baseline evals done" ) &
EV=$!
$PY - <<'P'
import json, random
N = {"omi2": 14000, "numina": 5000, "gsm8k_train": 6817, "magicoder": 7000, "magpie": 5000, "dolci": 9000, "constraints": 6000,
     "tulu_if": 8000, "rewrite": 3000, "summarize": 3000, "smoltalk_zh": 4000, "alpaca_zh": 8000}
by = {}
for f in ("data/teacher_v1/tasks_v2.jsonl", "data/teacher_v1_zh/tasks.jsonl"):
    for l in open(f):
        by.setdefault(json.loads(l)["id"].rsplit("_", 1)[0], []).append(l)
keep = []
for s, rows in by.items():
    keep += rows[:N.get(s, 0)]
random.Random(11).shuffle(keep); open("data/teacher_canto/tasks.jsonl", "w").writelines(keep); print("canto tasks", len(keep))
P
until grep -q "round1: Note evals done" $L; do sleep 30; done         # memory: start the teacher after the Note evaluations
BASE=8100 MPS=1 bash code/teacher_multi.sh 1 0.35 1024 > logs/teacher_canto_server.log 2>&1
for pass in 1 2; do
  STYLE=canto /opt/vllm-venv/bin/python code/teacher_gen.py data/teacher_canto/tasks.jsonl data/teacher_canto/teacher_out.jsonl --url http://127.0.0.1:8100/v1 --conc 1000 >> logs/teacher_gen_canto.log 2>&1
done; say "canto: teacher answers: $(wc -l < data/teacher_canto/teacher_out.jsonl) rows; $(tail -1 logs/teacher_gen_canto.log)"
$PY code/teacher_to_raw.py data/teacher_canto/teacher_out.jsonl data/teacher_canto/raw data/raw > logs/teacher_to_raw_canto.log 2>&1
$PY - <<'P' >> $L 2>&1
import glob, json, sys
sys.path.insert(0, "code"); from chat_eval import correct
n = bad = 0
with open("data/teacher_canto/rows_all.jsonl", "w") as f:
    for p in sorted(glob.glob("data/teacher_canto/raw/*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r.get("domain") == "math" and r.get("answer") is not None and not correct(r["messages"][-1]["content"], r["answer"]):
                bad += 1; continue
            f.write(l); n += 1
print(f"canto: {n} teacher rows kept, {bad} math rows dropped (teacher answer != gold)")
P
wait $EV
$PY code/onpolicy_gen.py $W data/teacher_canto/rows_all.jsonl data/teacher_canto/onpolicy_instruct.jsonl > logs/onpolicy_canto.log 2>&1
say "canto: on-policy answers of Canto-Instruct: $(tail -1 logs/onpolicy_canto.log)"
$PY code/build_pairs.py data/teacher_canto/onpolicy_instruct.jsonl data/teacher_canto/pairs.jsonl 6000 > logs/pairs_canto.log 2>&1
say "canto: pairs: $(tail -1 logs/pairs_canto.log)"; say "CANTO_STAGE1_DONE"
