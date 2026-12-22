"""Replay stream for SFT v3.1 (2026-11-27. SFT v3 lost HumanEval 60 -> 50 / 164: in plain completion
(signature + docstring, no chat template) it writes '# TODO: ...' comment loops instead of a body; the chat SFT data never shows a
docstring followed by its implementation as plain text. This adds completion-shaped Python to the pretraining replay that SFT
mixes in: every top-level function of the verified distillation solutions (N1 code_kod / code_sol, Python that parsed and, for
code_sol, matched the task) that has a docstring and a real body (no TODO / pass-only), written as source text with its imports
-- exactly the shape of a HumanEval prompt plus its completion. Benchmarks are excluded by the earlier decontamination of these
rows (decon_chat.py on the chat rows; the same solutions). The stream interleaves the existing replay docs (replay_saga.u32,
EOT-led uint32) with these code docs (~1 code doc per 3 replay docs), written to a NEW file.
usage: make_replay_v31.py OUT.u32     prints REPLAY_V31 {...}"""
import ast, json, re, sys
import numpy as np
from tokenizers import Tokenizer
OUT = sys.argv[1]
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); EOT = 0
M = '/opt/saga_chat/data/mix'
clean = set()
for t in ('code_kod', 'code_sol'):
    for l in open(f'{M}/v5_distill_{t}.clean.jsonl'): clean.add(json.loads(l)['id'])
PY = re.compile(r'```python\n(.*?)```', re.S); BAD = re.compile(r'TODO|your code here|^\s*pass\s*$', re.I | re.M)
docs, st = [], {'rows': 0, 'funcs': 0, 'skip_nodoc': 0, 'skip_bad': 0}
for f in ('/opt/saga_loop/distill/out/en500_N1.ver.jsonl', '/opt/saga_loop/distill/out/recovered/rec_N1.ver.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['task'] not in ('code_kod', 'code_sol') or r['id'] not in clean: continue
        m = PY.findall(r['response'])
        if not m: continue
        src = m[-1]
        try: tree = ast.parse(src)
        except SyntaxError: continue
        st['rows'] += 1
        lines = src.split('\n')
        imports = [ast.get_source_segment(src, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in tree.body:
            if not isinstance(n, ast.FunctionDef): continue
            if not ast.get_docstring(n) or len(n.body) < 2: st['skip_nodoc'] += 1; continue
            seg = ast.get_source_segment(src, n)
            if not seg or BAD.search(seg.split('"""')[-1] if '"""' in seg else seg): st['skip_bad'] += 1; continue
            docs.append(('\n'.join(imports) + '\n\n\n' if imports else '') + seg.rstrip() + '\n'); st['funcs'] += 1
code_tok = [[EOT] + tok.encode(d).ids for d in docs]
rep = np.memmap('/opt/saga_chat/data/replay_saga.u32', dtype=np.uint32, mode='r'); arr = np.asarray(rep)
starts = np.flatnonzero(arr == EOT); starts = np.append(starts, len(arr))
out = []; ci = 0; ntok_code = 0
for k in range(len(starts) - 1):
    out.append(arr[starts[k]:starts[k + 1]])
    if k % 3 == 2 and ci < len(code_tok): out.append(np.asarray(code_tok[ci], dtype=np.uint32)); ntok_code += len(code_tok[ci]); ci += 1
while ci < len(code_tok): out.append(np.asarray(code_tok[ci], dtype=np.uint32)); ntok_code += len(code_tok[ci]); ci += 1
np.concatenate(out).astype(np.uint32).tofile(OUT)
st.update(code_docs=len(docs), code_tokens=ntok_code, replay_tokens=int(len(arr)))
print('REPLAY_V31', json.dumps(st)); print('SAMPLE_DOC', json.dumps(docs[len(docs) // 2][:600]))
