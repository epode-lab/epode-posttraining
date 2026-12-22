"""Prompts for maths / code DPO round 2 (2026-11-27. On v3m+ (DPO v3m + N4 SFT).
Round 1 used competition maths (31% sample accuracy: too hard -> mostly unusable or noisy pairs; GSM8K did not move). Round 2:
  gsm  8,000 grade-school word problems (NuminaMath orca_math / gsm8k-train), gold answers, not used in N1 or N4
  math 3,000 MATH-level problems (synthetic_math / cn_k12 / math), not used before
  code 4,000 KodCode tasks with unit tests (N1 tasks whose teacher solution passed its tests, re-verified), not in round 1
usage: build_dpo4.py OUT.jsonl"""
import json, random, re, sys
OUT = sys.argv[1]; R = random.Random(28)
sys.argv = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0']
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
MATH, CODE, BIG = dg['MATH'], dg['CODE'], dg['BIG']
seen = set()
for f in ('/opt/saga_loop/distill/out/en500_N1.jsonl', '/opt/saga_loop/distill/out/en500_N1.jsonl.drops'):
    for l in open(f):
        r = json.loads(l)
        if r.get('task') == 'math_worked': seen.add(r['prompt'][len(MATH):].strip()[:200])
for l in open('/opt/saga_loop/distill/n4/in.jsonl'): seen.add(json.loads(l)['q'][:200])
used1 = {json.loads(l)['id'] for l in open('/opt/saga_chat/data/dpo/v3m/prompts.jsonl')}
rows = [json.loads(l) for l in open(f'{BIG}/math_big.jsonl')]; R.shuffle(rows)
gsm, mth = [], []
for r in rows:
    g = dg['boxed'](r['messages'][1]['content']); q = r['messages'][0]['content'].strip(); sr = r.get('src', '')
    if not g or dg['BAD_GOLD'].search(g) or dg['PROOF'].search(q) or not dg['english'](q) or len(g) > 40 or q[:200] in seen: continue
    if sr in ('nm_orca_math', 'nm_gsm8k') and len(gsm) < 8000: gsm.append(dict(id=f'd4g-{len(gsm)}', kind='math', gold=g, messages=[dict(role='user', content=q)]))
    elif sr in ('nm_synthetic_math', 'nm_cn_k12', 'nm_math') and len(mth) < 3000: mth.append(dict(id=f'd4m-{len(mth)}', kind='math', gold=g, messages=[dict(role='user', content=q)]))
    if len(gsm) >= 8000 and len(mth) >= 3000: break
TESTS = re.compile(r'Tests:\s*```python\n(.*?)```', re.S)
passed = {json.loads(l)['id'] for l in open('/opt/saga_chat/data/mix/v7_n1code_pass.jsonl')}
code = []
for l in open('/opt/saga_loop/distill/out/en500_N1.ver.jsonl'):
    r = json.loads(l)
    if r['task'] != 'code_kod' or r['id'] not in passed or 'c3-' + r['id'] in used1: continue
    m = TESTS.search(r['prompt'])
    if not m: continue
    q = r['prompt'][:-len(CODE)].strip() if r['prompt'].endswith(CODE) else r['prompt']
    code.append(dict(id='d4c-' + r['id'], kind='code', tests=m.group(1), messages=[dict(role='user', content=q)]))
R.shuffle(code); code = code[:4000]
with open(OUT, 'w') as fo:
    for x in gsm + mth + code: fo.write(json.dumps(x, ensure_ascii=False) + '\n')
print('DPO4_PROMPTS', json.dumps(dict(gsm=len(gsm), math=len(mth), code=len(code))))
