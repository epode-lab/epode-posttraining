#!/bin/bash
# stage1_zh.sh (B300): Chinese sources (fixed parser) -> Chinese open prompts -> index v1e -> Chinese teacher tasks -> teacher answers
# appended to the same teacher_out.jsonl (teacher_gen skips ids already done). Runs next to stage1_teacher.sh (English).
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
$PY code/prep_sources.py /opt/posttrain_v1/data 200000 > logs/prep_zh4.log 2>&1; say "zh sources: $(wc -l data/raw/smoltalk_zh.jsonl data/raw/alpaca_zh.jsonl 2>&1 | tr '\n' ' ')"
$PY code/make_open_prompts.py data/eval/open_prompts.jsonl data/raw/smoltalk_zh.jsonl > logs/open_prompts.log 2>&1; say "open prompts: $(cat logs/open_prompts.log)"
$PY - <<'P' >> $L 2>&1
import sys, json, pickle; sys.path.insert(0, 'code'); from decontam import grams
d = pickle.load(open('data/decontam/index_v1c.pkl', 'rb')); g = d['grams']; n = 0
for l in open('data/eval/open_prompts.decontam.jsonl'):
    g |= grams(json.loads(l)['text']); n += 1
d['report']['local:open_prompts'] = dict(items=n); pickle.dump(d, open('data/decontam/index_v1e.pkl', 'wb'))
print('index v1e: +', n, 'open prompts (en+zh), grams', len(g))
P
$PY - <<'P'
import json; c = json.load(open('configs/teacher_tasks_v1.json'))
c.update(out='/opt/posttrain_v1/data/teacher_v1_zh', decontam_index='/opt/posttrain_v1/data/decontam/index_v1e.pkl',
         per_source={'smoltalk_zh': 40000, 'alpaca_zh': 15000})
json.dump(c, open('configs/teacher_tasks_v1_zh.json', 'w'), indent=1)
P
$PY code/build_teacher_tasks.py configs/teacher_tasks_v1_zh.json > logs/teacher_tasks_zh.log 2>&1; say "zh tasks: $(wc -l < data/teacher_v1_zh/tasks.jsonl)"
/opt/vllm-venv/bin/python code/teacher_gen.py data/teacher_v1_zh/tasks.jsonl data/teacher_v1_zh/teacher_out.jsonl --conc 256 > logs/teacher_gen_zh.log 2>&1
say "zh teacher generation finished: $(tail -1 logs/teacher_gen_zh.log)"
