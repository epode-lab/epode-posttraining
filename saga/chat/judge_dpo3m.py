"""Check the on-policy samples and build maths / code preference pairs (2026-11-27; /opt/vllm-venv for Math-Verify).
  math: last \\boxed answer vs gold by symbolic equivalence (verify_math.py logic: letters for choices, LHS stripped)
  code: last ```python block written to solution.py, the task's tests run in a fresh temp dir (pytest-style test_* functions
        called directly), 10 s timeout
Per prompt with at least one correct and one incorrect reply: chosen = the shortest correct reply that ended by itself,
rejected = an incorrect reply (prefer one that ended by itself: the model's own confident mistake; else a cut-off one).
Prompts the model always solves or never solves give no pair. Output rows are train_dpo.py pairs.
usage: judge_dpo3m.py SAMPLES.jsonl PAIRS.jsonl     prints DPO3M_PAIRS {...}"""
import json, os, re, subprocess, sys, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
IN, OUT = sys.argv[1:3]
vm = open('/opt/saga_loop/distill/verify_math.py').read()
ns = {}; exec(vm[vm.index('import json, re, sys'):vm.index('n = k = 0')].replace('IN, OUT = sys.argv[1], sys.argv[2]; DROPS', 'DROPS'), ns)
PY = re.compile(r'```python\n(.*?)```', re.S)


def ok_math(r, t): return bool(ns['same'](r['gold'], ns['boxed'](t)))


def ok_code(r, t):
    m = PY.findall(t)
    if not m: return False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        open(f'{d}/solution.py', 'w').write(m[-1])
        open(f'{d}/run_tests.py', 'w').write(r['tests'] + '\n\nimport sys\n_f = [v for k, v in list(globals().items()) if k.startswith("test") and callable(v)]\n'
                                              'for f in _f: f()\nprint("ALL_PASS", len(_f))\n')
        try:
            p = subprocess.run([sys.executable, 'run_tests.py'], cwd=d, capture_output=True, text=True, timeout=10)
            return p.returncode == 0 and 'ALL_PASS' in p.stdout
        except Exception: return False


rows = [json.loads(l) for l in open(IN)]; st = Counter()
def judge(r):
    f = ok_math if r['kind'] == 'math' else ok_code
    return [(s, f(r, s['text'])) for s in r['samples']]
with ThreadPoolExecutor(48) as ex: res = list(ex.map(judge, rows))
with open(OUT, 'w') as fo:
    for r, js in zip(rows, res):
        k = r['kind']; good = [s for s, v in js if v and s['finish'] == 'stop']; bad = [s for s, v in js if not v]
        st[k + ':prompts'] += 1; st[k + ':acc_sum'] += sum(v for _, v in js) / max(1, len(js))
        if not good: st[k + ':none_correct'] += 1; continue
        if not bad: st[k + ':all_correct'] += 1; continue
        c = min(good, key=lambda s: len(s['text']))
        b = sorted(bad, key=lambda s: (s['finish'] != 'stop', -len(s['text'])))[0]
        fo.write(json.dumps(dict(id=r['id'], src=f'onpolicy_{k}', kind=f'{k}_correct_vs_wrong', messages=r['messages'], chosen=c['text'],
                                 rejected=b['text'], rejected_cut=b['finish'] != 'stop'), ensure_ascii=False) + '\n'); st[k + ':pairs'] += 1
for k in ('math', 'code'):
    if st[k + ':prompts']: st[k + ':mean_acc'] = round(st[k + ':acc_sum'] / st[k + ':prompts'], 3); del st[k + ':acc_sum']
print('DPO3M_PAIRS', json.dumps(st), flush=True)
