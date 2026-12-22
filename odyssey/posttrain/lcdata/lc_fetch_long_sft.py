#!/usr/bin/env python3
"""Download the long SFT / preference sets into /data/pt/lcdata/data/sft_raw/<name>/ (public repos, no token needed),
then print only their structure (keys, types, lengths) - never raw text."""
import json, os, sys
from huggingface_hub import hf_hub_download, HfApi
OUT = '/data/pt/lcdata/data/sft_raw'
SETS = {'LongAlign-10k': ('zai-org/LongAlign-10k', ['long.jsonl']),
        'LongCite-45k': ('zai-org/LongCite-45k', ['long.jsonl']),
        'LongWriter-6k': ('zai-org/LongWriter-6k', ['long.jsonl']),
        'LongReward-10k': ('zai-org/LongReward-10k', ['sft.jsonl', 'dpo-glm4-9b.jsonl', 'dpo-llama3.1-8b.jsonl']),
        'LongAlpaca-12k': ('Yukang/LongAlpaca-12k', None)}
def shape(x, d=0):
    if isinstance(x, dict): return {k: shape(v, d + 1) for k, v in x.items()} if d < 3 else 'dict'
    if isinstance(x, list): return [f'list[{len(x)}]', shape(x[0], d + 1) if x else None]
    if isinstance(x, str): return f'str[{len(x)}]'
    return type(x).__name__
for name, (repo, files) in SETS.items():
    files = files or [f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.endswith(('.json', '.jsonl'))]
    for f in files:
        p = hf_hub_download(repo, f, repo_type='dataset', local_dir=f'{OUT}/{name}')
        with open(p) as fh:
            head = fh.read(2)
        if head.startswith('['):
            rows = json.load(open(p)); first = rows[0]; n = len(rows)
        else:
            first = json.loads(open(p).readline()); n = sum(1 for _ in open(p))
        print(name, f, 'rows', n, json.dumps(shape(first))[:600], flush=True)
