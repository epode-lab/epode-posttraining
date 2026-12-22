#!/bin/bash
# stage1_teacher.sh (B300): Chinese sources -> held-out open prompts -> index v1d -> teacher tasks -> teacher answers.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
L=/opt/posttrain_v1/pipeline.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
$PY code/prep_sources.py /opt/posttrain_v1/data 200000 > logs/prep_zh3.log 2>&1; say "sources: $(wc -l data/raw/smoltalk_zh.jsonl data/raw/alpaca_zh.jsonl 2>&1 | tr '\n' ' ')"
$PY code/make_open_prompts.py data/eval/open_prompts.jsonl data/raw/smoltalk_zh.jsonl > logs/open_prompts.log 2>&1; say "open prompts: $(cat logs/open_prompts.log)"
$PY - <<'P' >> $L 2>&1
import sys, json, pickle; sys.path.insert(0, 'code'); from decontam import grams
d = pickle.load(open('data/decontam/index_v1c.pkl', 'rb')); g = d['grams']; n = 0
for l in open('data/eval/open_prompts.decontam.jsonl'):
    g |= grams(json.loads(l)['text']); n += 1
d['report']['local:open_prompts'] = dict(items=n); pickle.dump(d, open('data/decontam/index_v1d.pkl', 'wb'))
print('index v1d: +', n, 'open prompts, grams', len(g))
P
$PY code/build_teacher_tasks.py configs/teacher_tasks_v1.json > logs/teacher_tasks.log 2>&1; say "tasks: $(wc -l < data/teacher_v1/tasks.jsonl)"
/opt/vllm-venv/bin/python code/teacher_gen.py data/teacher_v1/tasks.jsonl data/teacher_v1/teacher_out.jsonl --conc 512 > logs/teacher_gen.log 2>&1
say "teacher generation finished: $(tail -1 logs/teacher_gen.log)"
