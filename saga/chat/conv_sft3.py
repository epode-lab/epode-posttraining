"""Saga Chat SFT v3 data from the verified English distillation set (2026-11-27; Chat v3
training approved). Only tasks whose prompt is a real user question become chat rows (the document-rewrite tasks are CPT data):
  math_worked  user = the problem (generator instruction stripped), assistant = worked solution, Math-Verify-checked \\boxed answer
  multistep    user = the word problem + its answer-format request, assistant = checked step-by-step solution
  code_sol / code_kod  user = the task (generator instruction stripped), assistant = approach + parsed python solution
  sem_nli      user = passage + question + options, assistant = checked short answer
  if_follow    user = the IFEval-style prompt, assistant = the reply that passes every lm-eval IFEval checker
Concise style (strong teacher + program checks + concise style): rows longer than the per-task cap in words are
dropped, \\boxed only in maths, a trailing "So the answer is X." duplicate collapsed, sign-offs were already stripped.
Writes one messages-jsonl per task to /opt/saga_chat/data/mix/v5_distill_<task>.jsonl (then decon_chat.py check -> .clean.jsonl).
usage: conv_sft3.py VER.jsonl [...]"""
import json, re, sys
from collections import Counter, defaultdict
sys.argv, files = [sys.argv[0]], sys.argv[1:]
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
sys.argv = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0']
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
MATH, MULTI, CODE = dg['MATH'], dg['MULTI'], dg['CODE']
CAP = dict(math_worked=700, multistep=250, code_sol=600, code_kod=600, sem_nli=150, if_follow=900)   # words
NORM = str.maketrans({'‑': '-', '‐': '-', '‒': '-', ' ': ' ', ' ': ' ', ' ': ' '})
out = defaultdict(list); st = Counter()
for f in files:
    for l in open(f):
        r = json.loads(l); t = r['task']
        if t not in CAP: continue
        q, a = r['prompt'], r['response'].strip().translate(NORM)
        if t == 'math_worked':
            q = q[len(MATH):].strip(); q = re.sub(r'^Problem:\s*', '', q)
        elif t in ('code_sol', 'code_kod'):
            q = q[:-len(CODE)].strip() if q.endswith(CODE) else q
        a = re.sub(r'(So the answer is [^\n]{1,40}\.)(\s*\1)+', r'\1', a)
        if t != 'math_worked' and '\\boxed' in a: st[t + ':boxed'] += 1; continue
        if len(a.split()) > CAP[t]: st[t + ':long'] += 1; continue
        out[t].append(dict(id=r['id'], src=f'distill_{t}', lang='en', messages=[dict(role='user', content=q.translate(NORM).strip()),
                                                                          dict(role='assistant', content=a)]))
        st[t] += 1
seen = set()
for t, rows in out.items():
    with open(f'/opt/saga_chat/data/mix/v5_distill_{t}.jsonl', 'w') as fo:
        for x in rows:
            k = x['messages'][0]['content']
            if k in seen: st[t + ':dupq'] += 1; continue
            seen.add(k); fo.write(json.dumps(x, ensure_ascii=False) + '\n')
print('CONV_SFT3', json.dumps(st))
