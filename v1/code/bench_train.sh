#!/bin/bash
# bench_train.sh (H100): 30 SFT steps of Note on the same data and seed with the per-expert loop vs torch._grouped_mm experts
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for g in ${GS:-0 1 2}; do
cat > configs/bench_g$g.json <<J
{"experiment": "bench-g$g", "model_dir": "/opt/posttrain_v1/weights/Note-0.5B-Instruct", "train": "/opt/posttrain_v1/data/b8_note/train.jsonl",
 "dev": "/opt/posttrain_v1/data/b8_note/dev.jsonl", "out": "/opt/posttrain_v1/runs/bench_g$g", "lr": 5e-6, "weight_decay": 0.0, "epochs": 1,
 "micro_tokens": ${MTB:-8000}, "grad_accum": 1, "warmup_ratio": 0.03, "min_lr_ratio": 0.1, "eval_every": 100000, "save_every": 0, "max_steps": 30,
 "router_lr_mult": 0.1, "init_special": false, "compile": $([ $g = 2 ] && echo false || echo true), "log_every": 1}
J
rm -rf runs/bench_g$g; SFT_MOE_GROUPED=$([ $g = 0 ] && echo 0 || echo 1) $PY code/sft_train.py configs/bench_g$g.json > logs/bench_g$g.log 2>&1
python3 -c "
import json; r=[json.loads(l) for l in open('runs/bench_g$g/log.jsonl')]; s=[x for x in r if x.get('event')=='step']
st=[x for x in s if x['step']>5]; print('grouped=$g', 'loss@1-3', [round(x['loss'],5) for x in s[:3]], 'gnorm@1-3', [x['gnorm'] for x in s[:3]],
 'median tok/s after step 5', sorted(x['tok_s'] for x in st)[len(st)//2], 'median step_s', sorted(x['step_s'] for x in st)[len(st)//2], 'peak GB', max(x['peak_alloc_gb'] for x in s))"
rm -rf runs/bench_g$g
done
