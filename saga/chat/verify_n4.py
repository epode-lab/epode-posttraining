"""Check N4 teacher replies and write SFT chat rows (2026-11-27; /opt/vllm-venv for Math-Verify).
  gsm / math: last \\boxed answer vs gold (verify_math.py: symbolic equivalence, letters for choices, LHS stripped)
  code: last ```python block -> solution.py, the task's tests run in a fresh temp dir (test_* functions called), 10 s timeout
Passing rows -> /opt/saga_chat/data/mix/v7_n4_{gsm,math,code}.jsonl (user = the bare question, assistant = the teacher reply),
plus v7_n4_codecomp.jsonl: for every passing solution function with a docstring, a completion-style turn (user: complete this
function, given its signature + docstring; assistant: the function) -- the HumanEval shape, in chat.
usage: verify_n4.py GEN_OUT.jsonl"""
import ast, json, os, re, subprocess, sys, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
IN = sys.argv[1]; M = '/opt/saga_chat/data/mix'
vm = open('/opt/saga_loop/distill/verify_math.py').read()
ns = {}; exec(vm[vm.index('import json, re, sys'):vm.index('n = k = 0')].replace('IN, OUT = sys.argv[1], sys.argv[2]; DROPS', 'DROPS'), ns)
PY = re.compile(r'```python\n(.*?)```', re.S)


def ok_code(tests, t):
    m = PY.findall(t)
    if not m: return False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        open(f'{d}/solution.py', 'w').write(m[-1])
        open(f'{d}/run_tests.py', 'w').write(tests + '\n\n_f = [v for k, v in list(globals().items()) if k.startswith("test") and callable(v)]\n'
                                              'for f in _f: f()\nprint("ALL_PASS", len(_f))\n')
        try:
            p = subprocess.run([sys.executable, 'run_tests.py'], cwd=d, capture_output=True, text=True, timeout=10)
            return p.returncode == 0 and 'ALL_PASS' in p.stdout
        except Exception: return False


rows = [json.loads(l) for l in open(IN)]; st = Counter()
def check(r):
    a = r['messages'][-1]['content']
    return ok_code(r['tests'], a) if r['kind'] == 'code' else bool(ns['same'](r['gold'], ns['boxed'](a)))
with ThreadPoolExecutor(64) as ex: res = list(ex.map(check, rows))
PFX = os.environ.get('OUTPFX', 'v7_n4')   # N5 writes v8_n5_*
out = {k: open(f'{M}/{PFX}_{k}.jsonl', 'w') for k in ('gsm', 'math', 'code', 'codecomp')}
for r, ok in zip(rows, res):
    k = r['kind']; st[k + ':total'] += 1
    if not ok: continue
    st[k + ':kept'] += 1; a = r['messages'][-1]['content'].strip()
    out[k].write(json.dumps(dict(id=r['id'], src=f'{PFX}_{k}', lang='en', messages=[dict(role='user', content=r['q']), dict(role='assistant', content=a)]), ensure_ascii=False) + '\n')
    if k == 'code':
        src = PY.findall(a)[-1]
        try: tree = ast.parse(src)
        except SyntaxError: continue
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and ast.get_docstring(n) and len(n.body) >= 2:
                seg = ast.get_source_segment(src, n); head = seg.split('\n')
                doc_end = n.body[0].end_lineno - n.lineno + 1      # signature + docstring lines
                stub = '\n'.join(head[:doc_end])
                out['codecomp'].write(json.dumps(dict(id=r['id'] + '-' + n.name, src='n4_codecomp', lang='en', messages=[
                    dict(role='user', content=f'Complete the following Python function.\n\n```python\n{stub}\n```'),
                    dict(role='assistant', content=f'```python\n{seg.rstrip()}\n```')]), ensure_ascii=False) + '\n'); st['codecomp'] += 1
for f in out.values(): f.close()
print('VERIFY_N4', json.dumps(st), flush=True)
