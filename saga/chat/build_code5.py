"""Extra code prompts for the Saga Chat v4 DPO (2026-11-28, HumanEval still ~29 after SFT v4 vs F3 36.6;
the lost HumanEval items are real logic errors, not format). KodCode tasks from the N1 run with their pytest-style tests
(same parsing as build_dpo3m.py), decontaminated (in v5_distill_code_kod.clean), and not in any SFT v4 set: the N1 teacher
reply failed its tests (so not in v7_n1code_pass) and the prompt text is in no code SFT file. Checked on-policy by
judge_dpo3m.py (unit tests).  usage: build_code5.py OUT.jsonl [N]"""
import json, random, re, sys
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 5000; R = random.Random(20261128)
sys.argv = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0']
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
CODE = dg['CODE']
M = '/opt/saga_chat/data/mix'
ids = lambda f: {json.loads(l)['id'] for l in open(f)}
key = lambda t: ' '.join(t.split())[:200]
clean = ids(f'{M}/v5_distill_code_kod.clean.jsonl') - ids(f'{M}/v7_n1code_pass.jsonl')
seen = set()
for f in ('v7_n1code_pass.jsonl', 'v7_n4_code.clean.jsonl', 'v5_distill_code_sol.sel.jsonl'):
    for l in open(f'{M}/{f}'):
        m = json.loads(l)['messages']; seen.add(key(m[1]['content'] if m[0]['role'] == 'system' else m[0]['content']))
for l in open('/opt/saga_chat/data/dpo/v3mc/prompts.jsonl'): seen.add(key(json.loads(l)['messages'][0]['content']))
TESTS = re.compile(r'Tests:\s*```python\n(.*?)```', re.S)
code = []
for f in ('/opt/saga_loop/distill/out/en500_N1.ver.jsonl', '/opt/saga_loop/distill/out/recovered/rec_N1.ver.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['task'] != 'code_kod' or r['id'] not in clean: continue
        q = r['prompt'][:-len(CODE)].strip() if r['prompt'].endswith(CODE) else r['prompt']
        m = TESTS.search(r['prompt'])
        if m and key(q) not in seen: seen.add(key(q)); code.append(dict(id='c5-' + r['id'], kind='code', tests=m.group(1), messages=[dict(role='user', content=q)]))
R.shuffle(code)
with open(OUT, 'w') as fo:
    for x in code[:N]: fo.write(json.dumps(x, ensure_ascii=False) + '\n')
print('CODE5_PROMPTS', json.dumps(dict(pool=len(code), kept=min(N, len(code)))), flush=True)
