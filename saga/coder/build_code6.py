"""Code tasks for the Saga Coder code push (2026-11-28on large-scale code DPO + completion-format distillation).
Pool: the N1 KodCode tasks with pytest-style tests (decontaminated: in v5_distill_code_kod.clean), same parsing as build_dpo3m.py.
Coder2 never trained on any of them (its SFT dropped the KodCode distill), so the whole pool is fresh for it. Two disjoint sets:
  distill.jsonl  N_D tasks for the teacher (Qwen3.8-Flash-Next): one self-contained module with the function(s) the tests call,
                 each with a docstring (summary, args / returns, a doctest-style example) -- the HumanEval / MBPP shape -- and
                 nothing else; verified by the tests afterwards (verify_code6.py)
  dpo.jsonl      N_P tasks in the chat format judge_dpo3m.py expects (kind code, tests), for on-policy pairs
usage: build_code6.py OUTDIR N_D N_P"""
import json, os, random, re, sys
O, ND, NP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs(O, exist_ok=True); R = random.Random(20261128)
sys.argv = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0']
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg); CODE = dg['CODE']
M = '/opt/saga_chat/data/mix'
clean = {json.loads(l)['id'] for l in open(f'{M}/v5_distill_code_kod.clean.jsonl')}
TESTS = re.compile(r'Tests:\s*```python\n(.*?)```', re.S)
pool, seen = [], set()
for f in ('/opt/saga_loop/distill/out/en500_N1.ver.jsonl', '/opt/saga_loop/distill/out/recovered/rec_N1.ver.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['task'] != 'code_kod' or r['id'] not in clean: continue
        q = r['prompt'][:-len(CODE)].strip() if r['prompt'].endswith(CODE) else r['prompt']
        m = TESTS.search(r['prompt']); key = ' '.join(q.split())[:200]
        if m and key not in seen: seen.add(key); pool.append((r['id'], q, m.group(1)))
R.shuffle(pool)
INSTR = ("\n\nWrite the solution as ONE self-contained Python module: the imports it needs, then the function(s) the tests call. "
         "Give every function a docstring in the style of a library function: a one-line summary, the arguments and the return value, "
         "and one or two doctest examples (>>> lines with their outputs). Then the implementation: correct, clear, idiomatic, no "
         "placeholder code. Do not include the tests, a main block, prints or any explanation. Output only one ```python block.")
with open(f'{O}/distill.jsonl', 'w') as fo:
    for i, q, t in pool[:ND]:
        fo.write(json.dumps(dict(id='c6d-' + i, kind='code6', lang_ok=True, tests=t, messages=[dict(role='user', content=q + INSTR)]), ensure_ascii=False) + '\n')
with open(f'{O}/dpo.jsonl', 'w') as fo:
    for i, q, t in pool[ND:ND + NP]:
        fo.write(json.dumps(dict(id='c6p-' + i, kind='code', tests=t, messages=[dict(role='user', content=q)]), ensure_ascii=False) + '\n')
print('CODE6_TASKS', json.dumps(dict(pool=len(pool), distill=min(ND, len(pool)), dpo=max(0, min(NP, len(pool) - ND)))), flush=True)
