"""Fixed evaluation protocol v2 (chat models): request builders and scorers.

All tasks: native chat template, 0-shot, greedy, same prompt text and same scorer for every model.
"""
import glob, gzip, hashlib, json, os, re, subprocess, tempfile, zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mtc

D = "/opt/epode_evaldata"
SRC_TEST = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.test.jsonl"
BEHAV48 = "/opt/epode_posttrain_upgrade_20261126/evaluation/heldout_behavior.jsonl"
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
CODE_PY = "/opt/omni-tide-20261102/.venv/bin/python"

# ----------------------------------------------------------------------------- generic text metrics
CJK = re.compile(r"[一-鿿]")


def rep_abnormal(text):
    """Abnormal repetition (fixed rule): looping tail, a dominating repeated line, or very low n-gram diversity."""
    t = text.strip()
    if len(t) < 40:
        return False
    tail = t[-1200:]
    for p in range(2, 201):  # exact period-p loop repeated >= 4 times at the end (>= 3 for long periods)
        need = 4 if p < 30 else 3
        if len(tail) >= p * need and len(set(tail[len(tail) - p * k - p: len(tail) - p * k] for k in range(need))) == 1:
            if len(tail[-p:].strip()) > 0:
                return True
    lines = [l.strip() for l in t.splitlines() if len(l.strip()) >= 8]
    if len(lines) >= 6:
        c = Counter(lines).most_common(1)[0][1]
        if c >= 4 and c / len(lines) >= 0.3:
            return True
    cjk = len(CJK.findall(t)) / max(1, len(t)) > 0.3
    units = re.sub(r"\s", "", t) if cjk else re.findall(r"\w+", t.lower())
    n = 8 if cjk else 4
    grams = [tuple(units[i:i + n]) for i in range(max(0, len(units) - n + 1))]
    if len(grams) >= 150 and len(set(grams)) / len(grams) < 0.35:
        return True
    return False


def basic_stats(recs):
    outs = [(o, f, n) for r in recs for o, f, n in zip(r["outputs"], r["finish"], r["ntok"])]
    m = len(outs) or 1
    return dict(n_gen=len(outs), natural_stop=sum(f == "stop" for _, f, _ in outs) / m,
                repetition=sum(rep_abnormal(o) for o, _, _ in outs) / m,
                mean_tokens=sum(n for _, _, n in outs) / m)


# ----------------------------------------------------------------------------- builders
def _h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def build_chat_open(n_each=150):
    """Heldout first-turn chat prompts from the group-split TEST split (never trained on)."""
    zh, en = [], []
    for line in open(SRC_TEST):
        d = json.loads(line)
        if d["category"] not in ("chat", "knowledge", "instruction", "rewrite", "multilingual", "safety"):
            continue
        msgs = d["messages"]
        if msgs[0]["role"] == "system":
            continue
        u = msgs[0]["content"]
        if not (8 <= len(u) <= 1500):
            continue
        (zh if d["language"] == "zh" else en).append((_h(d["id"]), d["id"], u))
    zh.sort(); en.sort()
    en = [x for x in en if len(CJK.findall(x[2])) == 0]
    reqs = []
    for lang, pool in (("zh", zh), ("en", en)):
        for _, i, u in pool[:n_each]:
            reqs.append(dict(id=f"chat_{lang}_{i}", lang=lang, messages=[{"role": "user", "content": u}], max_new=1024))
    return reqs


def build_gsm8k():
    import pandas as pd
    df = pd.read_parquet(f"{D}/openai__gsm8k/main/test-00000-of-00001.parquet")
    return [dict(id=f"gsm8k_{i}", messages=[{"role": "user", "content": r.question + MATH_SUFFIX}], max_new=1024,
                 answer=r.answer.split("####")[-1].strip().replace(",", "")) for i, r in df.iterrows()]


def build_math500():
    out = []
    for i, l in enumerate(open(f"{D}/HuggingFaceH4__MATH-500/test.jsonl")):
        d = json.loads(l)
        out.append(dict(id=f"math500_{i}", messages=[{"role": "user", "content": d["problem"] + MATH_SUFFIX}], max_new=1024,
                        answer=d["answer"], subject=d["subject"], level=d["level"]))
    return out


def build_ifeval():
    out = []
    for l in open(f"{D}/google__IFEval/ifeval_input_data.jsonl"):
        d = json.loads(l)
        out.append(dict(id=f"ifeval_{d['key']}", messages=[{"role": "user", "content": d["prompt"]}], max_new=1280, doc=d))
    return out


def build_multiif(langs=("English", "Chinese")):
    import pandas as pd
    df = pd.read_csv(f"{D}/facebook__Multi-IF/multiIF_20241018.csv")
    out = []
    for _, r in df.iterrows():
        if r["language"] not in langs:
            continue
        turns, docs = [], []
        for t in (1, 2, 3):
            p = r[f"turn_{t}_prompt"]
            if not isinstance(p, str):
                break
            turns.append(json.loads(p)["content"])
            docs.append(dict(instruction_id_list=json.loads(r[f"turn_{t}_instruction_id_list"]),
                             kwargs=[json.loads(k) for k in json.loads(r[f"turn_{t}_kwargs"])]))
        out.append(dict(id=f"multiif_{r['key']}", lang=r["language"], user_turns=turns, max_new=1280, docs=docs))
    return out


CODE_INSTR = "Complete the following Python function. Return the complete function, including the signature, in one ```python code block.\n\n```python\n{p}```"


def build_humaneval_plus():
    import pandas as pd
    df = pd.read_parquet(glob.glob(f"{D}/evalplus__humanevalplus/data/*.parquet")[0])
    return [dict(id=f"he_{r.task_id.replace('/', '_')}", messages=[{"role": "user", "content": CODE_INSTR.format(p=r.prompt)}],
                 max_new=1024, prompt=r.prompt, entry_point=r.entry_point, test=r.test) for r in df.itertuples()]


def build_mbpp_plus():
    import pandas as pd
    df = pd.read_parquet(glob.glob(f"{D}/evalplus__mbppplus/data/*.parquet")[0])
    out = []
    for r in df.itertuples():
        q = f"{r.prompt}\nYour code should pass this test:\n{list(r.test_list)[0]}\nReturn the Python function in one ```python code block."
        out.append(dict(id=f"mbpp_{r.task_id}", messages=[{"role": "user", "content": q}], max_new=1024,
                        test=r.test, test_imports=list(r.test_imports)))
    return out


def build_mtc():
    reqs = []
    for it in mtc.build():
        r = dict(it); r["max_new"] = 768
        reqs.append(r)
    return reqs


def build_behav48():
    out = []
    for l in open(BEHAV48):
        d = json.loads(l)
        out.append(dict(id=f"behav_{d.get('id', d.get('case_id'))}", messages=d["messages"], max_new=768, case=d))
    return out


BUILDERS = dict(chat_open=build_chat_open, mtc=build_mtc, ifeval=build_ifeval, multiif=build_multiif, gsm8k=build_gsm8k,
                math500=build_math500, humanevalplus=build_humaneval_plus, mbppplus=build_mbpp_plus)


# ----------------------------------------------------------------------------- scorers
def score_ifeval_like(doc, response):
    from lm_eval.tasks.ifeval import utils as U
    return U.process_results(doc, [response])


def boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
        k += 1
    return None


def gsm_pred(s):
    b = boxed(s)
    cand = b if b is not None else s
    cand = cand.replace(",", "").replace("$", "")
    xs = re.findall(r"-?\d+(?:\.\d+)?", cand)
    return xs[-1] if xs else None


def _num_eq(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except Exception:
        return False


GUARD = r'''
import os as _os, builtins as _b, shutil as _sh, subprocess as _sp, sys as _sys
import resource as _r
_r.setrlimit(_r.RLIMIT_AS, (8 << 30, 8 << 30))
_r.setrlimit(_r.RLIMIT_FSIZE, (1 << 20, 1 << 20))
for _n in ["kill","system","putenv","remove","removedirs","rmdir","fchdir","setuid","fork","forkpty","killpg","rename","renames",
           "truncate","replace","unlink","fchmod","fchown","chmod","chown","chroot","lchown","lchmod","link","symlink","execv","execve","spawnv"]:
    if hasattr(_os, _n): setattr(_os, _n, None)
_sh.rmtree = None; _sh.move = None; _sh.chown = None; _sp.Popen = None
'''


def run_program(code, timeout=20):
    """Run untrusted model code: unprivileged user, no capabilities, rlimits, guarded os/shutil/subprocess, timeout."""
    with tempfile.TemporaryDirectory(prefix="ev2code_") as d:
        os.chmod(d, 0o777)
        f = Path(d) / "prog.py"
        f.write_text(code)
        os.chmod(f, 0o644)
        cmd = ["setpriv", "--reuid=sbx", "--regid=sbx", "--clear-groups", "--inh-caps=-all", "--bounding-set=-all",
               "timeout", "-s", "KILL", str(timeout), CODE_PY, "-I", str(f)]
        try:
            p = subprocess.run(cmd, cwd=d, capture_output=True, timeout=timeout + 10, env={"PATH": "/usr/bin:/bin", "HOME": d})
            return p.returncode == 0, p.stderr[-400:].decode(errors="replace")
        except subprocess.TimeoutExpired:
            return False, "timeout"


def extract_code(text, entry=None):
    blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        m = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.S)  # unterminated block
        blocks = [m.group(1)] if m else [text]
    if entry:
        for b in blocks:
            if re.search(rf"def\s+{re.escape(entry)}\s*\(", b):
                return b
    for b in blocks:
        if "def " in b:
            return b
    return blocks[0]


def _imports(prompt):
    head = prompt.split("def ")[0]
    return "\n".join(l for l in head.splitlines() if re.match(r"(import\s+[\w\.]+|from\s+[\w\.]+\s+import\s+)", l))


def code_program(req, text):
    if req["id"].startswith("he_"):
        code = extract_code(text, req["entry_point"])
        if not re.search(rf"def\s+{re.escape(req['entry_point'])}\s*\(", code):
            code = req["prompt"] + code
        return "import math\nimport numpy as np\n" + _imports(req["prompt"]) + "\n" + GUARD + "\n" + code + "\n\n" + req["test"] + f"\n\ncheck({req['entry_point']})\n"
    code = extract_code(text)
    return "import math\nimport numpy as np\n" + "\n".join(req["test_imports"]) + "\n" + GUARD + "\n" + code + "\n\n" + req["test"] + "\n"


def score(task, reqs, recs):
    rmap = {r["id"]: r for r in recs}
    missing = [q["id"] for q in reqs if q["id"] not in rmap]
    pairs = [(q, rmap[q["id"]]) for q in reqs if q["id"] in rmap]
    res = dict(task=task, n=len(reqs), missing=len(missing), **basic_stats([r for _, r in pairs]))
    items = []
    if task == "chat_open":
        for lang in ("zh", "en"):
            sub = [r for q, r in pairs if q["lang"] == lang]
            for k, v in basic_stats(sub).items():
                res[f"{lang}_{k}"] = v
        for q, r in pairs:
            items.append(dict(id=q["id"], stop=r["finish"][0] == "stop", rep=rep_abnormal(r["outputs"][0])))
    elif task == "mtc":
        by = defaultdict(list); bl = defaultdict(list)
        for q, r in pairs:
            ok, why = mtc.check(q, r)
            by[q["type"]].append(ok); bl[q["lang"]].append(ok)
            items.append(dict(id=q["id"], ok=ok, why=why))
        res["pass_rate"] = sum(i["ok"] for i in items) / max(1, len(items))
        res.update({f"type_{k}": sum(v) / len(v) for k, v in sorted(by.items())})
        res.update({f"lang_{k}": sum(v) / len(v) for k, v in sorted(bl.items())})
    elif task == "ifeval":
        agg = defaultdict(list)
        for q, r in pairs:
            s = score_ifeval_like(q["doc"], r["outputs"][0])
            for k, v in s.items():
                agg[k].append(v)
            items.append(dict(id=q["id"], strict=s["prompt_level_strict_acc"]))
        for k, v in agg.items():
            if k.startswith("prompt"):
                res[k] = sum(v) / len(v)
            else:
                flat = [x for xs in v for x in xs]
                res[k] = sum(flat) / len(flat)
        res["ifeval_avg"] = sum(res[k] for k in ("prompt_level_strict_acc", "prompt_level_loose_acc", "inst_level_strict_acc", "inst_level_loose_acc")) / 4
    elif task == "multiif":
        per = defaultdict(lambda: defaultdict(list)); errs = 0
        for q, r in pairs:
            for t, (doc, out) in enumerate(zip(q["docs"], r["outputs"])):
                d = dict(key=0, prompt=q["user_turns"][t], instruction_id_list=doc["instruction_id_list"], kwargs=doc["kwargs"])
                try:
                    s = score_ifeval_like(d, out)
                    ps, ins = s["prompt_level_strict_acc"], s["inst_level_strict_acc"]
                except Exception:
                    errs += 1; ps, ins = False, [False] * len(doc["instruction_id_list"])
                for key in ("all", q["lang"]):
                    per[key][f"t{t+1}_prompt_strict"].append(ps)
                    per[key][f"t{t+1}_inst_strict"].extend(ins)
        for key, m in per.items():
            for k, v in sorted(m.items()):
                res[f"{key}_{k}"] = sum(v) / max(1, len(v))
            res[f"{key}_avg"] = sum(res[f"{key}_t{t}_{x}"] for t in (1, 2, 3) for x in ("prompt_strict", "inst_strict")) / 6
        res["score_errors"] = errs
    elif task == "gsm8k":
        ok = [_num_eq(gsm_pred(r["outputs"][0]), q["answer"]) for q, r in pairs]
        res["acc"] = sum(ok) / max(1, len(ok))
        items = [dict(id=q["id"], ok=o) for (q, _), o in zip(pairs, ok)]
    elif task == "math500":
        from math_verify import parse, verify
        ok = []
        for q, r in pairs:
            try:
                g = parse("$" + q["answer"] + "$"); p = parse(r["outputs"][0])
                ok.append(bool(verify(g, p)))
            except Exception:
                ok.append(False)
        res["acc"] = sum(ok) / max(1, len(ok))
        items = [dict(id=q["id"], ok=o) for (q, _), o in zip(pairs, ok)]
    elif task in ("humanevalplus", "mbppplus"):
        progs = [code_program(q, r["outputs"][0]) for q, r in pairs]
        with ThreadPoolExecutor(10) as ex:
            outs = list(ex.map(run_program, progs))
        res["pass@1_plus"] = sum(o for o, _ in outs) / max(1, len(outs))
        items = [dict(id=q["id"], ok=o, err=e[-200:]) for (q, _), (o, e) in zip(pairs, outs)]
    return res, items
