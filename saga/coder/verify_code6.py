"""Verify the teacher's completion-format code (2026-11-28) and turn it into plain-text training documents.
For each gen_chat output row: the last ```python block must parse, every top-level function must have a docstring and a real body
(no TODO / pass-only), and the task's tests must pass (run_tests the same way as judge_dpo3m.py, 10 s). Kept modules are written as
plain source documents -- the shape of a HumanEval / MBPP prompt plus its completion -- for the replay stream (make_replay_v6.py).
usage: verify_code6.py GEN_OUT.jsonl DOCS.jsonl     prints CODE6_VERIFY {...}"""
import ast, json, re, subprocess, sys, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
IN, OUT = sys.argv[1:3]
PY = re.compile(r'```python\n(.*?)```', re.S); BAD = re.compile(r'TODO|your code here|^\s*pass\s*$', re.I | re.M)


def check(r):
    m = PY.findall(r['messages'][-1]['content'])
    if not m: return 'no_code', None
    code = m[-1].strip()
    try: tree = ast.parse(code)
    except Exception: return 'syntax', None
    fns = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not fns: return 'no_function', None
    if any(not ast.get_docstring(f) for f in fns): return 'no_docstring', None
    if BAD.search(code): return 'placeholder', None
    if re.search(r'^\s*(print\(|if __name__)', code, re.M): return 'extra_code', None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        open(f'{d}/solution.py', 'w').write(code)
        open(f'{d}/run_tests.py', 'w').write(r['tests'] + '\n\nimport sys\n_f = [v for k, v in list(globals().items()) if k.startswith("test") and callable(v)]\n'
                                              'for f in _f: f()\nprint("ALL_PASS", len(_f))\n')
        try:
            p = subprocess.run([sys.executable, 'run_tests.py'], cwd=d, capture_output=True, text=True, timeout=10)
            if p.returncode == 0 and 'ALL_PASS' in p.stdout: return 'kept', code
            return 'tests_fail', None
        except Exception: return 'tests_timeout', None


rows = [json.loads(l) for l in open(IN)]
with ThreadPoolExecutor(48) as ex: res = list(ex.map(check, rows))
st = Counter(why for why, _ in res)
with open(OUT, 'w') as fo:
    for r, (why, code) in zip(rows, res):
        if code: fo.write(json.dumps(dict(id=r['id'], text=code + '\n'), ensure_ascii=False) + '\n')
print('CODE6_VERIFY', json.dumps(dict(st, total=len(rows))), flush=True)
