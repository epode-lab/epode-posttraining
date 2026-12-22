#!/bin/bash
# canto_stage1b.sh (B300): Canto stage 1 sized for the 22:30Z stop. Baseline evaluations are handled by repair_evals.sh.
#   24K prompts get Canto-style teacher answers now; finished answers only, math checked against gold;
#   Canto-Instruct answers 12K of them (greedy, ~5 prompts/s); flagged answers become preference pairs.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
W=weights/Canto-3.3B-Instruct; mkdir -p data/teacher_canto
$PY - <<'P'
import json, random
N = {"omi2": 5000, "numina": 1500, "gsm8k_train": 2500, "magicoder": 3000, "magpie": 1500, "dolci": 3000, "constraints": 1500,
     "tulu_if": 2000, "rewrite": 500, "summarize": 500, "smoltalk_zh": 1000, "alpaca_zh": 2500}
by = {}
for f in ("data/teacher_v1/tasks_v2.jsonl", "data/teacher_v1_zh/tasks.jsonl"):
    for l in open(f):
        by.setdefault(json.loads(l)["id"].rsplit("_", 1)[0], []).append(l)
keep = []
for s, rows in by.items():
    keep += rows[:N.get(s, 0)]
random.Random(11).shuffle(keep); open("data/teacher_canto/tasks.jsonl", "w").writelines(keep); print("canto tasks", len(keep))
P
BASE=8100 MPS=1 bash code/teacher_multi.sh 1 0.3 1024 > logs/teacher_canto_server.log 2>&1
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
shuf -n 12000 --random-source=<(yes) data/teacher_canto/rows_all.jsonl > data/teacher_canto/rows_onpolicy.jsonl
$PY code/onpolicy_gen.py $W data/teacher_canto/rows_onpolicy.jsonl data/teacher_canto/onpolicy_instruct.jsonl > logs/onpolicy_canto.log 2>&1
say "canto: on-policy answers of Canto-Instruct: $(tail -1 logs/onpolicy_canto.log)"
$PY code/build_pairs.py data/teacher_canto/onpolicy_instruct.jsonl data/teacher_canto/pairs.jsonl 6000 > logs/pairs_canto.log 2>&1
say "canto: pairs: $(tail -1 logs/pairs_canto.log | cut -c1-300)"; say "CANTO_STAGE1_DONE"
