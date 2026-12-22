#!/usr/bin/env python3
"""verify.py: check(reply, gold, task) -> bool for the rows of gen_code_trace.py and gen_repo_tasks.py. Standard library only.

Lenient about form: `Answer:` / `答案：` (any case, markdown bold, code ticks, code block on the next lines), quotes, final punctuation,
a derivation before or after, sets in any order and as bullets. Strict about content: the whole answer must match; two answer lines that
disagree are wrong (no hedging). Without an answer line only a reply that consists of nothing but the answer is accepted."""
import ast
import io
import re
import tokenize

COMPARE = {"code_call_chain": "value", "code_method_resolution": "value", "code_config_layers": "value", "code_object_state": "value",
           "code_registry_aggregate": "value", "code_which_raises": "name",
           "repo_define": "path", "repo_callers": "set", "repo_importers": "set", "repo_signature": "signature", "repo_next_line": "line"}
_MARK = re.compile(r"^[\s>#*_\-]*(?:the\s+)?(?:final\s+)?(?:answer|最终答案|答案)\s*(?:is|是|为)?\s*[*_]*\s*[:：]\s*(.*)$", re.I)
_QUOTES = {"“": "”", "‘": "’", '"': '"', "'": "'", "`": "`", "「": "」"}


def answers(reply):
    """All answer candidates: one per marked line (or the block that follows an empty marked line)."""
    lines = reply.replace("\r", "").strip().split("\n"); out = []
    for i, s in enumerate(lines):
        m = _MARK.match(s)
        if not m: continue
        a = re.sub(r"^[*_]{2,}\s*", "", m.group(1)).strip()
        if not a or a.startswith("```"):                # block form: up to the closing fence or the next blank line
            rest = lines[i + 1:]
            if a.startswith("```"): rest = [a] + rest
            while rest and not rest[0].strip(): rest = rest[1:]
            block = []
            if rest and rest[0].lstrip().startswith("```"):
                for t in rest[1:]:
                    if t.lstrip().startswith("```"): break
                    block.append(t)
            else:
                for t in rest:
                    if not t.strip() or _MARK.match(t): break
                    block.append(t)
            a = "\n".join(block).strip()
        out.append(a)
    if out: return [a for a in out if a]
    body = reply.strip(); f = re.fullmatch(r"```\w*\n(.*?)\n?```", body, re.S)
    return [f.group(1).strip() if f else body] if body else []


def _unwrap(s, quotes=True):
    """Strip markdown emphasis, code ticks, one or more layers of matching quotes and final punctuation."""
    prev = None; s = s.strip()
    while s != prev:
        prev = s
        for w in ("**", "__"):
            if len(s) > 4 and s.startswith(w) and s.endswith(w) and not re.fullmatch(r"__\w+__", s): s = s[2:-2].strip()
        if s.endswith("**") and "**" not in s[:-2]: s = s[:-2].strip()
        if len(s) > 1 and s[0] in _QUOTES and s[-1] == _QUOTES[s[0]] and (quotes or s[0] == "`") and s[0] not in s[1:-1]: s = s[1:-1].strip()
        if quotes: s = re.sub(r"[.。;；,，]+$", "", s).strip()
    return s


def _ws(s): return re.sub(r"\s+", " ", s).strip()


def _value(a, g):
    a, g = _ws(_unwrap(a)), _ws(_unwrap(g))
    if a == g: return True
    if re.fullmatch(r"-?\d+", g):
        t = a.replace("−", "-")
        if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", t): t = t.replace(",", "")
        return re.fullmatch(r"[+-]?\d+(\.0+)?", t) is not None and int(t.split(".")[0]) == int(g)
    return False


def _name(a, g):
    f = lambda s: re.sub(r"\(\)$", "", re.sub(r"^(?:def|class)\s+", "", _unwrap(s))).strip()
    return f(a) == f(g)


def _path(a, g):
    f = lambda s: re.sub(r"^(?:\./)+", "", _unwrap(s).replace("\\", "/"))
    return f(a) == f(g)


def _items(s):
    if isinstance(s, (list, tuple, set)): s = "\n".join(s)
    s = _unwrap(s)
    if len(s) > 1 and s[0] + s[-1] in ("[]", "{}", "()"): s = s[1:-1]
    parts = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", p) for line in s.split("\n") for p in re.split(r"[,，、;；]", line)]
    parts = [q for p in parts for q in re.split(r"\s+(?:and|和)\s+", re.sub(r"^\s*(?:and|和)\s+", "", p))]
    out = [re.sub(r"\(\)$", "", re.sub(r"^\./", "", _unwrap(p))) for p in parts]
    return [x for x in out if x]


def _set(a, g):
    x, y = _items(a), _items(g); return bool(y) and set(x) == set(y)


def norm_signature(s):
    """Canonical (name, arguments, return annotation) of `def f(a, b=1) -> int:` in any spacing; None when it cannot be parsed."""
    s = re.sub(r"^(async\s+)?def\s+", "", _ws(_unwrap(s, quotes=False)).rstrip(".。;")).rstrip(":").strip()
    try: n = ast.parse(f"def {s}: pass").body[0]
    except (SyntaxError, ValueError, IndexError): return None
    if not isinstance(n, ast.FunctionDef): return None
    return n.name, ast.dump(n.args), ast.dump(n.returns) if n.returns else ""


def _signature(a, g):
    x = norm_signature(a); return x is not None and x == norm_signature(g)


def _code_tokens(s):
    """Token texts of one source line, comments and layout dropped, string quotes normalised; None when it cannot be tokenised."""
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(s.strip() + "\n").readline):
            if t.type in (tokenize.COMMENT, tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER): continue
            v = t.string
            if t.type == tokenize.STRING:
                try: v = repr(ast.literal_eval(v))
                except (SyntaxError, ValueError): pass        # f-strings are compared as written
            out.append(v)
    except (tokenize.TokenError, IndentationError, SyntaxError): return None
    return out


def _line(a, g):
    if a.strip().startswith("`") and a.strip().endswith("`"): a = a.strip().strip("`")
    if _ws(a) == _ws(g): return True
    x = _code_tokens(a); return bool(x) and x == _code_tokens(g)


_CMP = {"value": _value, "name": _name, "path": _path, "set": _set, "signature": _signature, "line": _line}


def comparison(task, gold=None, meta=None):
    """Comparison of a task; the registry family asks for a number, a name or a set, told apart by meta.answer_type or by the gold."""
    if meta and meta.get("answer_type") in _CMP: return meta["answer_type"]
    if task == "code_registry_aggregate" and isinstance(gold, str) and "," in gold: return "set"
    return COMPARE.get(task, "value")


def check(reply, gold, task, meta=None):
    """True when the reply gives the gold answer. task: the `task` field of the row (meta["task"] in pool rows); an unknown task is
    compared as a plain value. meta is optional."""
    if not isinstance(reply, str): return False
    f = _CMP[comparison(task, gold, meta)]; cand = answers(reply)
    if not cand: return False
    return all(_accept(f, a, gold) for a in cand)


def _accept(f, a, gold):
    if f(a, gold): return True
    if f in (_value, _name, _path):                    # `42 (from pkg/a.py)`, `42, because ...`: accept the answer before a clear break
        m = re.match(r"(.+?)(?:\s+[(（]|（|[,，;；]?\s+(?:because|since|as)\b|，?因为|\s+[-–—]\s+|\.\s+[A-Z])", a, re.S)
        if m and f(m.group(1), gold): return True
    return False


def score_row(reply, row):
    """Convenience for pool rows: 1.0 / 0.0."""
    m = row.get("meta") or {}; return 1.0 if check(reply, row["gold"], m.get("task") or row.get("task") or "", m) else 0.0
