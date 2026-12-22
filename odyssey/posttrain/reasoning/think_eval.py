#!/usr/bin/env python3
"""think_eval.py: answer extraction, scoring and mode comparison for think and direct replies (standard library; math_verify used if installed).

Rule: only the text after the think block is scored. A block that never closes has no answer and is wrong (the 12-18 evaluation read the last 400
characters instead, which credits values the user never sees). Without a block the whole reply is the answer. The per-task rules after that
are those of engine/pt_eval.py and chat_eval.py, so direct-mode numbers stay comparable:
  math   last \\boxed{}, else last number        code   longest fenced Python block, else the whole answer
  mc     letter_new                              exact  value of the last "Answer:" / "答案：" line, else a one-line answer
Command line: think_eval.py THINK.jsonl DIRECT.jsonl [--run-code] [--out OUT.json]
  rows {"id", "task", "reply", "gold" | "tests", optional "ok", "n_tok", "stop"}. Tasks without a rule here (e.g. ifeval) need "ok", computed by the
  caller on answer_part(reply)."""
from __future__ import annotations
import argparse, json, math, random, re, sys
from think_format import CLOSE, NUM, OPEN, est_tokens, exact_value, last_boxed, longest_block, split, validate

_ANS = re.compile(r"(?:answer|correct (?:option|choice))\s*(?:is|:)[^A-Za-z\n]{0,14}(?:\\boxed\{)?\(?([A-J])\)?(?![A-Za-z])|\\boxed\{\(?([A-J])\)?\}|答案[是为：:\s]*[（(]?([A-J])")


def letter_new(a):
    """Copy of engine/pt_eval.letter_new (that module needs torch); test_reasoning.py checks that both agree."""
    m = None
    for m in _ANS.finditer(a): pass
    if m: return next(g for g in m.groups() if g)
    p = re.search(r"\(([A-J])\)", a)
    if p: return p.group(1)
    lines = [l for l in a.strip().splitlines() if l.strip()]
    s = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z'’])", lines[-1]) if lines else []
    return s[-1] if s else None


def answer_part(reply, prefilled=False):
    return split(reply, prefilled)[1]


def extract(task, reply, prefilled=False):
    """The final answer of a reply in either mode, or None."""
    a = answer_part(reply, prefilled)
    if not a: return None
    if task == "math":
        b = last_boxed(a)
        if b is not None: return b.strip()
        n = NUM.findall(a.replace("$", "")); return n[-1].replace(",", "").rstrip(".") if n else None
    if task == "code":
        c = longest_block(a); return a if c is None else c
    if task == "mc": return letter_new(a)
    if task == "exact":
        v = exact_value(a); return v if v is not None else (a if "\n" not in a else None)
    raise ValueError(f"no extraction rule for task {task!r}")


# ---------------------------------------------------------------------------------------------------------------- equality
def norm_math(s):
    s = str(s).strip().strip("$").strip()
    s = re.sub(r"\\(?:left|right|,|;|!|:|displaystyle)(?![A-Za-z])", "", s); s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", s); s = re.sub(r"\^\{?\\circ\}?|\\?%|\\\$|\$", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s) if not re.search(r"[(\[{]\s*-?\d+,", s) else s
    s = re.sub(r"\s+", "", s); s = re.sub(r"\\frac(\d)(\d)(?!\d)", r"\\frac{\1}{\2}", s); s = re.sub(r"^[a-zA-Z]=", "", s)
    return s.rstrip(".")


def as_number(s):
    """float of a plain number or simple fraction, else None."""
    s = norm_math(s); m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s) or re.fullmatch(r"(-?)(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", s)
    try:
        v = float(m.group(1) + "1") * float(m.group(2)) / float(m.group(3)) if m else (float(s) if re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)", s) else None)
        return v if v is None or math.isfinite(v) else None
    except (ValueError, ZeroDivisionError): return None


def math_equal(pred, gold):
    """Equal as normalised text or number; otherwise math_verify decides if it is installed (call from the main thread: it uses signals)."""
    if pred is None: return False
    a, b = norm_math(pred), norm_math(gold)
    if a and a == b: return True
    x, y = as_number(pred), as_number(gold)
    if x is not None and y is not None: return abs(x - y) <= 1e-6 * max(1.0, abs(y))
    if len(str(pred)) > 300 or re.search(r"\^\s*\{?\s*\d{3,}|!\s*!|\^\s*\{[^}]*\^", str(pred)): return False     # can hang sympy
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + str(gold) + "$"), parse("$" + str(pred) + "$")))
    except Exception: return False


def exact_equal(pred, gold):
    n = lambda s: re.sub(r"\s+", " ", str(s)).strip().strip("\"'`*“”").rstrip(".。").strip().lower()
    return pred is not None and (n(pred) == n(gold) or (as_number(pred) is not None and as_number(pred) == as_number(gold)))


def score(task, reply, gold=None, tests=None, prefilled=False, run_tests=None):
    """True / False. Code needs run_tests(code, tests) -> (passed, total), e.g. rl_rewards.run_tests; it is never executed implicitly."""
    x = extract(task, reply, prefilled)
    if x is None: return False
    if task == "math": return math_equal(x, gold)
    if task == "mc": return x == str(gold).strip().strip("()").upper()
    if task == "exact": return any(exact_equal(x, g) for g in (gold if isinstance(gold, (list, tuple)) else [gold]))
    if run_tests is None: raise ValueError("code scoring needs run_tests")
    p, n = run_tests(x, tests); return n > 0 and p == n


# ---------------------------------------------------------------------------------------------------------------- reports
def token_cost(reply, n_tok=None, prefilled=False, count=None):
    """(thinking tokens, answer tokens). With count (text -> tokens) exact per part; with only the reply's n_tok it is shared by estimated size."""
    th, an, _ = split(reply, prefilled)
    if count is not None: return count(th) if th else 0, count(an) if an else 0
    t, a = est_tokens(th), est_tokens(an)
    if n_tok is None: return t, a
    t = int(round(n_tok * t / (t + a))) if t + a else 0; return t, n_tok - t


def report(rows, mode, prefilled=False, count=None):
    """Per-task report of scored rows {"task", "reply", "ok", optional "n_tok", "stop"}; percentages. malformed = has a tag but breaks the format
    (includes unterminated); no_block = think mode reply without any tag; unexpected_block = tags in direct mode."""
    by = {}
    for r in rows: by.setdefault(r["task"], []).append(r)
    out = {}
    for task, rs in sorted(by.items()):
        n = len(rs); c = dict(malformed=0, unterminated=0, no_block=0, unexpected_block=0); th = an = 0; errs = {}
        for r in rs:
            tagged = OPEN in r["reply"] or CLOSE in r["reply"] or prefilled; e = validate(r["reply"], mode, prefilled)
            struct = [] if not tagged else [x for x in validate(r["reply"], "think", prefilled) if x != "thinking_copies_answer"]
            c["malformed"] += bool(struct); c["unterminated"] += "unterminated" in struct
            c["no_block"] += "no_block" in e; c["unexpected_block"] += "unexpected_block" in e
            for x in e: errs[x] = errs.get(x, 0) + 1
            a, b = token_cost(r["reply"], r.get("n_tok"), prefilled, count); th += a; an += b
        ok = sum(float(r["ok"]) for r in rs)
        out[task] = dict(n=n, acc=round(100 * ok / n, 2), **{k + "_pct": round(100 * v / n, 2) for k, v in c.items()}, think_tokens=round(th / n, 1), answer_tokens=round(an / n, 1),
                         tokens_per_correct=round((th + an) / ok, 1) if ok else None, errors=errs)
        if all("stop" in r for r in rs): out[task]["stop_pct"] = round(100 * sum(bool(r["stop"]) for r in rs) / n, 2)
    return out


def paired_bootstrap(a, b, resamples=4000, seed=1222, level=0.95):
    """a, b: scores (0/1 or fractions) of the SAME items -> difference mean(a) - mean(b) in points with a percentile interval from resampling
    items, the discordant counts and the exact two-sided sign test on them (McNemar)."""
    if len(a) != len(b) or not a: raise ValueError("paired results need two equally long, non-empty lists")
    d = [float(x) - float(y) for x, y in zip(a, b)]; n = len(d); rng = random.Random(seed)
    bs = sorted(sum(rng.choices(d, k=n)) / n for _ in range(resamples)); t = (1 - level) / 2
    lo, hi = bs[int(t * (resamples - 1))], bs[int(math.ceil((1 - t) * (resamples - 1)))]
    w, l = sum(x > 0 for x in d), sum(x < 0 for x in d); m = w + l
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(w, l) + 1)) / 2 ** m) if m else 1.0
    return dict(n=n, acc_a=round(100 * sum(map(float, a)) / n, 2), acc_b=round(100 * sum(map(float, b)) / n, 2), diff=round(100 * sum(d) / n, 2),
                ci=[round(100 * lo, 2), round(100 * hi, 2)], level=level, a_better=w, b_better=l, sign_test_p=round(p, 5))


def compare_modes(think_rows, direct_rows, **kw):
    """Paired difference think - direct per task (items joined on (task, id); unmatched items are counted, not used)."""
    def index(rows):
        d = {(r["task"], r["id"]): r for r in rows}
        if len(d) != len(rows): raise ValueError("duplicate (task, id) in the results")
        return d
    A, B = index(think_rows), index(direct_rows); common = sorted(set(A) & set(B), key=str); out = {}
    for task in sorted({k[0] for k in common}):
        ks = [k for k in common if k[0] == task]; r = paired_bootstrap([A[k]["ok"] for k in ks], [B[k]["ok"] for k in ks], **kw)
        out[task] = dict(r, unmatched=sum(k[0] == task for k in set(A) ^ set(B)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare think and direct replies to the same items.")
    ap.add_argument("think"); ap.add_argument("direct"); ap.add_argument("--out"); ap.add_argument("--run-code", action="store_true", help="execute code replies against their tests")
    a = ap.parse_args(argv); runner = None
    if a.run_code: from rl_rewards import run_tests as runner
    def load(p):
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for r in rows:
            if r["task"] in ("math", "mc", "exact") and "gold" in r: r["ok"] = score(r["task"], r["reply"], r["gold"])
            elif r["task"] == "code" and runner and "tests" in r: r["ok"] = score("code", r["reply"], tests=r["tests"], run_tests=runner)
            elif "ok" not in r: raise SystemExit(f"{p}: item {r.get('id')} of task {r['task']} has neither a usable gold answer nor ok")
        return rows
    T, D = load(a.think), load(a.direct); res = dict(think=report(T, "think"), direct=report(D, "direct"), difference=compare_modes(T, D))
    s = json.dumps(res, ensure_ascii=False, indent=1); print(s)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f: f.write(s + "\n")


if __name__ == "__main__": main()
