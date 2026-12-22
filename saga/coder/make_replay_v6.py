"""Replay stream with test-verified completion-shaped code (2026-11-28, Saga Coder code push). Interleaves the existing replay
docs (replay_saga.u32, EOT-led uint32) with the verified teacher modules from verify_code6.py (one code doc after every replay doc,
the rest appended), written to a NEW file. pack_sft.py mixes it in as --replay with a share, so the Coder sees plain
'signature + docstring + body' text, the HumanEval / MBPP shape, next to its chat SFT data.
usage: make_replay_v6.py DOCS.jsonl OUT.u32 [CODE_DOCS_PER_REPLAY_DOC=3]     prints REPLAY_V6 {...}"""
import json, sys
import numpy as np
from tokenizers import Tokenizer
DOCS, OUT = sys.argv[1:3]; PER = int(sys.argv[3]) if len(sys.argv) > 3 else 3
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); EOT = 0
docs = [json.loads(l)['text'] for l in open(DOCS)]
code_tok = [[EOT] + tok.encode(d).ids for d in docs]
rep = np.memmap('/opt/saga_chat/data/replay_saga.u32', dtype=np.uint32, mode='r'); arr = np.asarray(rep)
starts = np.flatnonzero(arr == EOT); starts = np.append(starts, len(arr))
out, ci, ncode = [], 0, 0
for k in range(len(starts) - 1):
    out.append(arr[starts[k]:starts[k + 1]])
    for _ in range(PER):   # PER code docs after every replay doc: the packer reads the stream from the start, so the code must be dense there
        if ci < len(code_tok): out.append(np.asarray(code_tok[ci], dtype=np.uint32)); ncode += len(code_tok[ci]); ci += 1
while ci < len(code_tok): out.append(np.asarray(code_tok[ci], dtype=np.uint32)); ncode += len(code_tok[ci]); ci += 1
np.concatenate(out).astype(np.uint32).tofile(OUT)
print('REPLAY_V6', json.dumps(dict(code_docs=len(docs), code_tokens=ncode, replay_tokens=int(len(arr)))), flush=True)
print('SAMPLE_DOC', json.dumps(docs[len(docs) // 2][:700]), flush=True)
