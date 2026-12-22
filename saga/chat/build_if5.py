"""IF prompts for the Saga Chat v4 DPO (2026-11-28. Program-checkable instruction-following prompts
with no teacher reply, for on-policy pairs (judge_if.py):
  1. the N3 ifhard / iflang prompts that never made it into SFT (teacher reply failed its checks or was dropped), minus the
     rows decon_chat.py removed
  2. new prompts built exactly like build_n3.py (same constraint sampler, same base-question pools) from base questions
     N3 never used, with another seed
usage: build_if5.py OUT.jsonl [N_NEW]      (/opt/vllm-venv/bin/python, lm_eval)"""
import json, os, sys
OUT = sys.argv[1]; NNEW = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
src = open('/opt/saga_loop/code/build_n3.py').read()
ns = {'__name__': 'build_if5'}
sys.argv = ['build_n3.py', '/tmp/build_if5_unused']
exec(src[:src.index('pool = qa[:60000]')], ns)     # same seed: reproduces N3's shuffle of the base-question pools
ns['R'].seed(20261128)                              # then a new seed for the constraints
qa, mcq, extra, cons, q, R = ns['qa'], ns['mcq'], ns['extra'], ns['cons'], ns['q'], ns['R']
M = '/opt/saga_chat/data/mix'; N3 = '/opt/saga_loop/distill/n3'
used = set()
for f in ('v6_n3_ifhard.clean.jsonl', 'v6_n3_iflang.clean.jsonl'):
    for l in open(f'{M}/{f}'): used.add(json.loads(l)['id'])
for f in ('re_ifhard.clean.jsonl.removed.jsonl', 're_iflang.clean.jsonl.removed.jsonl'):
    if os.path.exists(f'{N3}/{f}'):
        for l in open(f'{N3}/{f}'): used.add(json.loads(l)['id'])
old = [json.loads(l) for l in open(f'{N3}/A.in.jsonl')]
seen_q = {r['messages'][0]['content'].split('\n\n')[0].strip() for r in old}
rows = [r for r in old if r['kind'] in ('ifhard', 'iflang') and r['id'] not in used]
n_old = len(rows)
# new prompts: base questions no N3 prompt used (N3 took qa[:85000], mcq[:18000], extra[:17000] after its shuffle)
fresh = [r for r in qa[85000:] + mcq[18000:] + extra[17000:] if q(r) not in seen_q]
R.shuffle(fresh); k = 0
for r in fresh[:NNEW]:
    base = q(r); cs = cons(R.choice([1, 2, 2, 3]), base)
    rows.append(dict(id=f'if5-{k}', kind='ifhard', base_src=r['src'], instruction_id_list=[c[0] for c in cs], kwargs=[c[2] for c in cs],
                     messages=[dict(role='user', content=base + '\n\n' + ' '.join(c[1] for c in cs))])); k += 1
with open(OUT, 'w') as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + '\n')
print('IF5_PROMPTS', json.dumps(dict(n3_unused=n_old, new=k, total=len(rows), fresh_pool=len(fresh))), flush=True)
