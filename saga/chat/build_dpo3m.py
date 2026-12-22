"""Prompts for the maths / code DPO of Saga Chat v3 (2026-11-27, MMLU recovered afterwards).
On-policy preference pairs need prompts with a programmatic checker:
  math (8,000)  verified distillation problems with a gold answer (N1 math_worked, decontaminated by decon_chat.py), NOT the 30k
                rows SFT v3 trained on; user turn = the bare problem, as in conv_sft3.py
  code (4,000)  KodCode tasks with their pytest-style tests (N1 code_kod, decontaminated, not in SFT v3's 20k); user turn = the
                task as in conv_sft3.py (it shows the tests), tests kept for the checker
usage: build_dpo3m.py OUT.jsonl     prints DPO3M_PROMPTS {kind: n}"""
import json, random, re, sys
OUT = sys.argv[1]; R = random.Random(20261127)
sys.argv = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0']
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
MATH, CODE = dg['MATH'], dg['CODE']
M = '/opt/saga_chat/data/mix'
ids = lambda f: {json.loads(l)['id'] for l in open(f)}
clean = {t: ids(f'{M}/v5_distill_{t}.clean.jsonl') - ids(f'{M}/v5_distill_{t}.sel.jsonl') for t in ('math_worked', 'code_kod')}
TESTS = re.compile(r'Tests:\s*```python\n(.*?)```', re.S)
math, code = [], []
for f in ('/opt/saga_loop/distill/out/en500_N1.ver.jsonl', '/opt/saga_loop/distill/out/recovered/rec_N1.ver.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['task'] == 'math_worked' and r['id'] in clean['math_worked'] and r.get('gold'):
            q = re.sub(r'^Problem:\s*', '', r['prompt'][len(MATH):].strip())
            math.append(dict(id='m3-' + r['id'], kind='math', gold=r['gold'], messages=[dict(role='user', content=q)]))
        elif r['task'] == 'code_kod' and r['id'] in clean['code_kod']:
            q = r['prompt'][:-len(CODE)].strip() if r['prompt'].endswith(CODE) else r['prompt']
            m = TESTS.search(r['prompt'])
            if m: code.append(dict(id='c3-' + r['id'], kind='code', tests=m.group(1), messages=[dict(role='user', content=q)]))
R.shuffle(math); R.shuffle(code)
rows = math[:8000] + code[:4000]
with open(OUT, 'w') as fo:
    for x in rows: fo.write(json.dumps(x, ensure_ascii=False) + '\n')
print('DPO3M_PROMPTS', json.dumps(dict(math=min(8000, len(math)), code=min(4000, len(code)), math_pool=len(math), code_pool=len(code))))
