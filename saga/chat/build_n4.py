"""N4 maths / code distillation prompts (2026-11-27.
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
sys.argv = [sys.argv[0], 'code_kod', '/dev/null', '200000', '20261127']
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
MATH, CODE, BIG = dg['MATH'], dg['CODE'], dg['BIG']; R = random.Random(4)
seen = set()
for f in ('/opt/saga_loop/distill/out/en500_N1.jsonl', '/opt/saga_loop/distill/out/en500_N1.jsonl.drops'):
    for l in open(f):
        r = json.loads(l)
        if r.get('task') in ('math_worked', 'code_kod'): seen.add(r['prompt'][:300])
rows = [json.loads(l) for l in open(f'{BIG}/math_big.jsonl')]; R.shuffle(rows)
gsm, mth = [], []
for r in rows:
    g = dg['boxed'](r['messages'][1]['content']); q = r['messages'][0]['content'].strip(); sr = r.get('src', '')
    if not g or dg['BAD_GOLD'].search(g) or dg['PROOF'].search(q) or not dg['english'](q) or len(g) > 40: continue
    if (MATH + q)[:300] in seen: continue
    if sr in ('nm_orca_math', 'nm_gsm8k') and len(gsm) < 40000: gsm.append((sr, q, g))
    elif sr in ('nm_synthetic_math', 'nm_cn_k12', 'nm_math') and len(mth) < 20000: mth.append((sr, q, g))
    if len(gsm) >= 40000 and len(mth) >= 20000: break
TESTS = re.compile(r'Tests:\s*```python\n(.*?)```', re.S)
dg['TASK'] = 'code_kod'; dg['N'] = 200000; dg['R'] = random.Random(20261127)
code = []
for it in dg['items']():
    p = it['prompt']
    if p[:300] in seen: continue
    m = TESTS.search(p)
    if m and 'from solution import' in m.group(1): code.append((it['src'], p, m.group(1)))
    if len(code) >= 30000: break
with open(OUT, 'w') as fo:
    for k, (sr, q, g) in enumerate(gsm + mth):
        kind = 'gsm' if sr in ('nm_orca_math', 'nm_gsm8k') else 'math'
        fo.write(json.dumps(dict(id=f'n4{kind}-{k}', kind=kind, src=sr, gold=g, q=q, messages=[dict(role='user', content=MATH + q)]), ensure_ascii=False) + '\n')
    for k, (sr, p, t) in enumerate(code):
        q = p[:-len(CODE)].strip() if p.endswith(CODE) else p
        fo.write(json.dumps(dict(id=f'n4code-{k}', kind='code', src=sr, tests=t, q=q, messages=[dict(role='user', content=p)]), ensure_ascii=False) + '\n')
print('N4_PROMPTS', json.dumps(dict(gsm=len(gsm), math=len(mth), code=len(code))))
