#!/usr/bin/env python3
"""Probe one ProLong MDS shard: download it, parse the MDS v2 layout by hand, print structure only (no raw text)."""
import json, os, sys, struct
import numpy as np
from huggingface_hub import hf_hub_download
repo, sub = sys.argv[1], sys.argv[2]          # e.g. princeton-nlp/prolong-data-64K book-65536/proc00-64
idx = json.load(open(hf_hub_download(repo, f'{sub}/index.json', repo_type='dataset')))
sh = idx['shards'][0]; print('shard meta', {k: sh[k] for k in ('column_encodings', 'column_names', 'column_sizes', 'samples')})
p = hf_hub_download(repo, f"{sub}/{sh['raw_data']['basename']}", repo_type='dataset')
b = open(p, 'rb').read()
n = struct.unpack('<I', b[:4])[0]; offs = np.frombuffer(b, np.uint32, n + 1, 4)
print('n', n, 'first offsets', offs[:3].tolist(), 'file', len(b))
s = b[offs[0]:offs[1]]
nvar = sum(1 for x in sh['column_sizes'] if x is None)
sizes = np.frombuffer(s, np.uint32, nvar, 0); print('var sizes', sizes.tolist())
pos = 4 * nvar; cols = {}
for name, enc, fs in zip(sh['column_names'], sh['column_encodings'], sh['column_sizes']):
    ln = fs if fs is not None else int(sizes[[i for i, x in enumerate(sh['column_sizes']) if x is None].index(sh['column_names'].index(name)) if False else 0])
    cols[name] = (enc, fs)
# walk var columns in order
vi = 0; pos = 4 * nvar
for name, enc, fs in zip(sh['column_names'], sh['column_encodings'], sh['column_sizes']):
    ln = fs if fs is not None else int(sizes[vi]); vi += fs is None
    raw = s[pos:pos + ln]; pos += ln
    print(name, enc, 'bytes', ln, 'head bytes', list(raw[:12]))
