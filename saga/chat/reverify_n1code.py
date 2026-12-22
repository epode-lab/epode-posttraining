"""Re-check the N1 KodCode teacher solutions by running their unit tests (2026-11-27). N1 kept code that parsed and defined the
required function; the tests in each task were never run. All N1 code_kod rows whose task carries pytest-style tests, decontaminated
(v5_distill_code_kod.clean ids), are re-checked: the solution passes all tests -> chat row in v7_n1code_pass.jsonl. A second KodCode
scan found no further unseen test-carrying tasks, so this is the main pool of test-verified code.
usage: reverify_n1code.py      prints REVERIFY_N1CODE {...}"""
import json, re, subprocess, sys, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
M = '/opt/saga_chat/data/mix'
clean = {json.loads(l)['id'] for l in open(f'{M}/v5_distill_code_kod.clean.jsonl')}
sys.argv = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0']
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg); CODE = dg['CODE']
TESTS = re.compile(r'Tests:\s*```python\n(.*?)```', re.S); PY = re.compile(r'```python\n(.*?)```', re.S)
rows = []
for f in ('/opt/saga_loop/distill/out/en500_N1.ver.jsonl', '/opt/saga_loop/distill/out/recovered/rec_N1.ver.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['task'] == 'code_kod' and r['id'] in clean:
            m = TESTS.search(r['prompt'])
            if m and 'from solution import' in m.group(1): rows.append((r, m.group(1)))


def ok(item):
    r, tests = item; m = PY.findall(r['response'])
    if not m: return False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        open(f'{d}/solution.py', 'w').write(m[-1])
        open(f'{d}/run_tests.py', 'w').write(tests + '\n\n_f = [v for k, v in list(globals().items()) if k.startswith("test") and callable(v)]\n'
                                              'for f in _f: f()\nprint("ALL_PASS", len(_f))\n')
        try:
            p = subprocess.run([sys.executable, 'run_tests.py'], cwd=d, capture_output=True, text=True, timeout=10)
            return p.returncode == 0 and 'ALL_PASS' in p.stdout
        except Exception: return False


with ThreadPoolExecutor(64) as ex: res = list(ex.map(ok, rows))
st = Counter(total=len(rows))
with open(f'{M}/v7_n1code_pass.jsonl', 'w') as fo:
    for (r, _), v in zip(rows, res):
        if not v: continue
        q = r['prompt'][:-len(CODE)].strip() if r['prompt'].endswith(CODE) else r['prompt']
        fo.write(json.dumps(dict(id=r['id'], src='n1code_pass', lang='en', messages=[dict(role='user', content=q), dict(role='assistant', content=r['response'].strip())]),
                            ensure_ascii=False) + '\n'); st['pass'] += 1
print('REVERIFY_N1CODE', json.dumps(st), flush=True)
