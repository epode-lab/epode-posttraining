"""[code-only second scan over all KodCode docs, new seed, excluding N1 and n4/in.jsonl] N4 maths / code distillation prompts (2026-11-27.
DPO v3m (IFEval 59.2, at-cap 13.7%) lost GSM8K 73.6 -> 70.5 and HumanEval 60 -> 49 / 164 vs F3. Its N1 maths were mostly
competition problems (31% sample accuracy) -- little grade-school multi-step practice, the GSM8K skill. N4 targets both, all
answers checked by program afterwards:
  gsm   40,000 grade-school word problems (NuminaMath orca_math / gsm8k-train sources) with gold answers
  math  20,000 MATH-level problems (synthetic_math / cn_k12 / math sources) with clean short gold answers
  code  30,000 KodCode tasks that carry pytest-style tests (solutions are kept only if the tests pass)
Problems already used in N1 (kept or dropped) are excluded. Items are gen_chat.py rows: messages = [the teacher prompt],
q = the bare user question used for the SFT row, gold / tests for the checker.
usage: build_n4.py OUT.jsonl"""
import json, random, re, sys
OUT = sys.argv[1]
sys.argv = [sys.argv[0], 'code_kod', '/dev/null', '600000', '20261128']
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
MATH, CODE, BIG = dg['MATH'], dg['CODE'], dg['BIG']; R = random.Random(4)
seen = set()
for f in ('/opt/saga_loop/distill/out/en500_N1.jsonl', '/opt/saga_loop/distill/out/en500_N1.jsonl.drops'):
    for l in open(f):
        r = json.loads(l)
        if r.get('task') in ('math_worked', 'code_kod'): seen.add(r['prompt'][:300])
gsm, mth = [], []
prev = {json.loads(l)['q'][:300] for l in open('/opt/saga_loop/distill/n4/in.jsonl')}
TESTS = re.compile(r'Tests:\s*```python\n(.*?)```', re.S)
dg['TASK'] = 'code_kod'; dg['N'] = 600000; dg['R'] = random.Random(20261128)
code = []
for it in dg['items']():
    p = it['prompt']
    if p[:300] in seen: continue
    q0 = p[:-len(CODE)].strip() if p.endswith(CODE) else p
    if q0[:300] in prev: continue
    m = TESTS.search(p)
    if m and 'from solution import' in m.group(1): code.append((it['src'], p, m.group(1)))
    if len(code) >= 25000: break
with open(OUT, 'w') as fo:
    for k, (sr, q, g) in enumerate(gsm + mth):
        kind = 'gsm' if sr in ('nm_orca_math', 'nm_gsm8k') else 'math'
        fo.write(json.dumps(dict(id=f'n4{kind}-{k}', kind=kind, src=sr, gold=g, q=q, messages=[dict(role='user', content=MATH + q)]), ensure_ascii=False) + '\n')
    for k, (sr, p, t) in enumerate(code):
        q = p[:-len(CODE)].strip() if p.endswith(CODE) else p
        fo.write(json.dumps(dict(id=f'n4codeb-{k}', kind='code', src=sr, tests=t, q=q, messages=[dict(role='user', content=p)]), ensure_ascii=False) + '\n')
print('N4_PROMPTS', json.dumps(dict(gsm=len(gsm), math=len(mth), code=len(code))))
