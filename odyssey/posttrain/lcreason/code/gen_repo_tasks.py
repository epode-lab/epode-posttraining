#!/usr/bin/env python3
"""gen_repo_tasks.py: tasks about REAL repositories whose answers follow from static analysis of exactly the files that are shown.

Input: jsonl rows {"id", "files": [{"path", "text"}]} (or --dump: one concatenated text file per repository, split with --header_regex).
Tasks: repo_define (file that defines X), repo_callers (all functions that call X), repo_signature, repo_importers (files that import Y),
repo_next_line (cross-file completion of the next line). The analysis is conservative: a candidate is dropped as soon as anything could make
the answer debatable (second definition, alias, star import, X passed around as a value, a file that mentions X but does not parse, ...).
Train / dev / test use disjoint seeds AND disjoint repositories (by a hash of the repository id).

example: python3 gen_repo_tasks.py --repos repos.jsonl --per_repo 4 --lengths 16000,32000,64000 --split train --out_chat a.jsonl --out_pool b.jsonl"""
import argparse
import ast
import hashlib
import json
import random
import re
import sys
import warnings
from collections import defaultdict

from common import CONTROL, HEADER_RE, STYLES, Writer, add_output_args, build_prompt, instance_seed, make_counter, render_files, split_dump

TASKS = ["repo_define", "repo_callers", "repo_signature", "repo_importers", "repo_next_line"]
SET_RANGE = (2, 12)


def repo_split(repo_id):
    """96 % train, 2 % dev, 2 % test, fixed by the repository id."""
    h = int(hashlib.sha1(str(repo_id).encode()).hexdigest(), 16) % 100
    return "train" if h < 96 else "dev" if h < 98 else "test"


# ---------------------------------------------------------------- static analysis
STDLIB = set(getattr(sys, "stdlib_module_names", ())) or set("""abc argparse array ast asyncio base64 bisect builtins bz2 calendar cgi cmd code codecs collections
concurrent configparser contextlib copy csv ctypes dataclasses datetime decimal difflib dis email enum errno fnmatch fractions functools gc getpass gettext glob graphlib
gzip hashlib heapq hmac html http imaplib importlib inspect io ipaddress itertools json keyword linecache locale logging lzma mailbox math mimetypes mmap multiprocessing
numbers operator os pathlib pdb pickle pkgutil platform plistlib pprint profile pstats queue random re readline resource runpy sched secrets select selectors shelve shlex
shutil signal site smtplib socket socketserver sqlite3 ssl stat statistics string struct subprocess symtable sys sysconfig syslog tarfile tempfile test textwrap threading
time timeit token tokenize tomllib trace traceback tracemalloc turtle types typing unicodedata unittest urllib uuid venv warnings wave weakref webbrowser xml xmlrpc
zipfile zipimport zlib zoneinfo""".split())
UNSURE = "?"                             # member of a resolution that may be wrong, e.g. `import json` next to a file pkg/json.py


def _group(path):
    """Top folder of a joined repository (repo_1/...), else ""."""
    m = re.match(r"repo_\d+(?=/)", path); return m.group(0) if m else ""


class FileInfo(ast.NodeVisitor):
    """Definitions, imports, name uses and calls of one parsed file."""
    def __init__(self, path, text):
        self.path = path; self.text = text; self.lines = text.split("\n")
        self.defs = []                   # (name, node, qualname, kind: function | class | method | nested)
        self.bound = defaultdict(int)    # names bound by assignment, argument, loop, with, except, global ...
        self.imports = []                # (module, level, name or None, asname or None, node)
        self.calls = []                  # (called expression, function that directly contains it or None, ambiguous context, node)
        self.loads = defaultdict(int); self.attrs = defaultdict(int); self.strings = set()
        self.scope = []; self.amb = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); self.tree = ast.parse(text)
        self.visit(self.tree)

    def _function(self, n):
        self.amb += 1                     # decorators, defaults and annotations are not part of the body
        for x in n.decorator_list + [n.args] + ([n.returns] if n.returns else []): self.visit(x)
        self.amb -= 1; self._enter(n, "def")

    def _enter(self, n, what):
        fn = any(k == "def" for k, _ in self.scope); kind = "class" if what == "class" else "nested" if fn else "method" if self.scope else "function"
        self.defs.append((n.name, n, ".".join([x for _, x in self.scope] + [n.name]), "nested" if what == "class" and self.scope else kind))
        self.scope.append((what, n.name))
        for x in n.body: self.visit(x)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_ClassDef(self, n):
        self.amb += 1
        for x in n.decorator_list + n.bases + n.keywords: self.visit(x)
        self.amb -= 1; self._enter(n, "class")

    def visit_Lambda(self, n):
        self.amb += 1; self.generic_visit(n); self.amb -= 1

    def visit_arg(self, n): self.bound[n.arg] += 1; self.generic_visit(n)
    def visit_ExceptHandler(self, n): self.bound[n.name] += 1; self.generic_visit(n)
    def visit_Global(self, n):
        for x in n.names: self.bound[x] += 1
    visit_Nonlocal = visit_Global

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Load): self.loads[n.id] += 1
        else: self.bound[n.id] += 1

    def visit_Attribute(self, n):
        self.attrs[n.attr] += 1
        if not isinstance(n.ctx, ast.Load): self.bound[n.attr] += 1
        self.generic_visit(n)

    def visit_Constant(self, n):
        if isinstance(n.value, str) and len(n.value) < 200: self.strings.add(n.value)

    def visit_Import(self, n):
        for a in n.names: self.imports.append((a.name, 0, None, a.asname, n))

    def visit_ImportFrom(self, n):
        for a in n.names: self.imports.append((n.module or "", n.level, a.name, a.asname, n))

    def visit_Call(self, n):
        depth = sum(1 for k, _ in self.scope if k == "def"); owner = ".".join(x for _, x in self.scope) if depth else None
        self.calls.append((n.func, owner, bool(self.amb) or depth > 1 or (depth == 1 and self.scope[-1][0] != "def"), n)); self.generic_visit(n)


class RepoIndex:
    """files: [(path, text)] exactly as shown to the model."""
    def __init__(self, files):
        self.files = dict(files); self.info = {}; self.bad = []; self.suffix = defaultdict(set)
        for p, t in files:
            if not p.endswith((".py", ".pyi")):
                if p.endswith((".pyx", ".pxd", ".ipynb", ".in", ".j2", ".tmpl")): self.bad.append(p)
                continue
            parts = re.sub(r"\.pyi?$", "", p).split("/")
            if parts[-1] == "__init__": parts = parts[:-1]
            for i in range(len(parts)): self.suffix[".".join(parts[i:])].add(p)
            try: self.info[p] = FileInfo(p, t)
            except (SyntaxError, ValueError, RecursionError): self.bad.append(p)
        self.defs = defaultdict(list); self.bound = defaultdict(int)
        for p, f in self.info.items():
            for d in f.defs: self.defs[d[0]].append((p, d))
            for k, v in f.bound.items(): self.bound[k] += v
        self.roots = {}                  # directories from which absolute imports can start, per joined repository
        for g in {_group(p) for p in self.files}:
            dirs = [p.split("/")[:-1] for p in self.files if _group(p) == g and p.endswith(".py")] or [[]]; top = []
            for level in zip(*dirs):
                if len(set(level)) > 1 or "/".join(top + [level[0], "__init__.py"]) in self.files: break
                top.append(level[0])
            self.roots[g] = {x for t in (g, "/".join(top)) for x in [t] + [(t + "/" if t else "") + d for d in ("src", "lib", "python", "source")]}
        self.words = {p: set(re.findall(r"\w+", self.files[p])) for p in self.bad}

    def resolve(self, module, level, path):
        """Files that `module`, imported in `path`, can mean."""
        if level:
            base = path.split("/")[:-level]
            if level > len(path.split("/")): return set()
            stem = "/".join(base + (module.split(".") if module else []))
            return {c for c in (stem + ".py", (stem + "/" if stem else "") + "__init__.py", stem + ".pyi") if c in self.files}
        g = _group(path); out = {p for p in self.suffix.get(module, ()) if _group(p) == g}; sure = set()
        for p in out:
            q = re.sub(r"(?:/__init__)?\.pyi?$", "", p); root = q[:-len(module)].rstrip("/")
            if root == "" or (module.split(".")[0] not in STDLIB and (root in self.roots[g] or root == path.rpartition("/")[0])): sure.add(p)
        return out if out == sure else out | {UNSURE}

    def unique_def(self, name):
        """(path, definition) when `name` is defined exactly once in everything shown and is never rebound; else None."""
        d = self.defs.get(name, [])
        if len(d) != 1 or self.bound.get(name) or name.startswith("__") or len(name) < 4: return None
        if any(name in w for w in self.words.values()): return None
        pat = re.compile(rf"\b(?:def|class)\s+{re.escape(name)}\b")
        if sum(len(pat.findall(t)) for t in self.files.values()) != 1: return None     # e.g. a second definition inside a string or a document
        return d[0]

    # -------- callers
    def callers(self, name):
        """[(path, qualname, call node)] of all functions that call the top-level function `name`; None when anything is unclear."""
        u = self.unique_def(name)
        if not u or u[1][3] != "function": return None
        home = u[0]; out = []
        for p, f in self.info.items():
            if name in f.strings and not self._only_all(f, name): return None           # possible getattr / registry by name
            uses = f.loads.get(name, 0); at = f.attrs.get(name, 0); mod_alias, direct = set(), p == home
            for mod, lvl, nm, asn, node in f.imports:
                tgt = self.resolve(mod, lvl, p)
                if nm is None:
                    if tgt == {home}: mod_alias.add(asn or mod)
                elif nm == name:
                    if asn and asn != name: return None
                    if tgt != {home} and not self._reexports(tgt, name, home): return None
                    direct = True
                elif nm == "*":
                    if home in tgt and (uses or at): return None
                elif asn == name: return None
                else:
                    sub = self.resolve((mod + "." if mod else "") + nm, lvl, p)
                    if sub == {home}: mod_alias.add(asn or nm)
            if uses and not direct: return None
            nu = na = 0
            for func, owner, amb, node in f.calls:
                if isinstance(func, ast.Name) and func.id == name: nu += 1
                elif isinstance(func, ast.Attribute) and func.attr == name:
                    if ast.unparse(func.value) not in mod_alias: return None
                    na += 1
                else: continue
                if amb: return None
                if owner == name and p == home: return None                               # recursion: "calls X" would be debatable
                if owner: out.append((p, owner, node))
            if nu != uses or na != at: return None                                         # used as a value somewhere
        return out

    @staticmethod
    def _only_all(f, name):
        """True when the string occurs only in __all__."""
        n = 0
        for x in f.tree.body:
            if isinstance(x, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in x.targets):
                n += sum(isinstance(c, ast.Constant) and c.value == name for c in ast.walk(x))
        return n == sum(isinstance(c, ast.Constant) and c.value == name for c in ast.walk(f.tree))

    def _reexports(self, targets, name, home):
        if len(targets) != 1: return False
        p = next(iter(targets)); f = self.info.get(p)
        return f is not None and any(nm == name and not asn and self.resolve(m, l, p) == {home} for m, l, nm, asn, _ in f.imports)

    # -------- importers
    def importers(self, path):
        """{file: import node} of all files that directly import the module at `path`; None when an import cannot be attributed."""
        out = {}; stem = re.sub(r"\.pyi?$", "", path).split("/")[-1]
        if any(stem in w for w in self.words.values()): return None
        for p, f in self.info.items():
            if p == path: continue
            if any(re.search(rf"(?:^|\.){re.escape(stem)}$", s) and "." in s for s in f.strings): return None      # maybe importlib
            for mod, lvl, nm, asn, node in f.imports:
                cand = [self.resolve(mod, lvl, p)] if mod or (lvl and nm == "*") else []
                if nm and nm != "*": cand.append(self.resolve((mod + "." if mod else "") + nm, lvl, p))
                for c in cand:
                    if path in c and len(c) > 1: return None
                    if c == {path}: out.setdefault(p, node)
        return out

    def external_importers(self, top):
        """The same for a top-level package that is not part of the repository."""
        if any(top in w for w in self.words.values()) or any(k.split(".")[0] == top for k in self.suffix): return None
        return {p: next(x[4] for x in f.imports if not x[1] and x[0].split(".")[0] == top) for p, f in self.info.items() if any(not x[1] and x[0].split(".")[0] == top for x in f.imports)}


# ---------------------------------------------------------------- task builders: -> dict(gold, q, hint, evidence [(path, text offset, length)], steps) or None
def _span(f, node):
    """(offset, length) of the first line of a node inside the file text."""
    line = getattr(node, "lineno"); off = sum(len(x) + 1 for x in f.lines[:line - 1]); return off, len(f.lines[line - 1])


def _stem_leaks(path, name):
    a = re.sub(r"\W|_", "", path.split("/")[-1].rsplit(".", 1)[0]).lower(); b = name.replace("_", "").lower()
    return len(a) > 2 and (a in b or b in a)


H_PATH = {"en": "Give the file path exactly as in the listing.", "zh": "按上文所示写出文件路径。"}
H_FUNCS = {"en": "Give all names separated by commas, methods as `Class.method`, without paths; the order does not matter.", "zh": "用逗号分隔列出全部名称，方法写成 `类名.方法名`，不带路径，顺序不限。"}
H_PATHS = {"en": "Give all file paths separated by commas; the order does not matter.", "zh": "用逗号分隔列出全部文件路径，顺序不限。"}
H_SIG = {"en": "Write it as `name(parameters) -> return annotation` with the parameter names, order, annotations and defaults of the source.", "zh": "按 `函数名(参数) -> 返回注解` 的形式写，参数名、顺序、注解和默认值与源码一致（源码没有返回注解就不写）。"}
H_LINE = {"en": "Give only that one line of code.", "zh": "只写这一行代码。"}


def t_define(ix, rng):
    names = [n for n in sorted(ix.defs) if len(n) > 5 and ix.unique_def(n)]; rng.shuffle(names)
    for n in names:
        p, (_, node, qual, kind) = ix.unique_def(n)
        if kind == "nested" or _stem_leaks(p, n) or n.startswith("test"): continue
        what = {"class": ("class", "类"), "method": ("method", "方法")}.get(kind, ("function", "函数")); off, ln = _span(ix.info[p], node); ln = max(ln, 1)
        return dict(gold=p, q={"en": f"In which file is the {what[0]} `{n}` defined?", "zh": f"{what[1]} `{n}` 定义在哪个文件里？"}, hint=H_PATH, evidence=[(p, off, ln)],
                    steps={"en": [f"{p} contains the definition of `{qual}`"], "zh": [f"{p} 中有 `{qual}` 的定义"]}, target=n)
    return None


def t_callers(ix, rng):
    names = [n for n in sorted(ix.defs) if ix.unique_def(n) and ix.unique_def(n)[1][3] == "function"]; rng.shuffle(names)
    for n in names:
        c = ix.callers(n)
        if not c: continue
        by = {}
        for p, q, node in c: by.setdefault((p, q), node)
        quals = [q for _, q in by]
        if not SET_RANGE[0] <= len(quals) <= SET_RANGE[1] or len(set(quals)) != len(quals) or len({p for p, _ in by}) < 2: continue
        home, d = ix.unique_def(n); ev = [(home, *_span(ix.info[home], d[1]))] + [(p, *_span(ix.info[p], node)) for (p, _), node in by.items()]
        line = lambda p, node: ix.info[p].lines[node.lineno - 1].strip()[:120]
        st = [(p, q, line(p, node)) for (p, q), node in by.items()]
        return dict(gold=", ".join(sorted(quals)), q={"en": f"Which functions or methods in this code base call `{n}` (defined in {home}) in their body? Ignore calls at module or class level.", "zh": f"这个代码库中，哪些函数或方法在函数体里调用了 `{n}`（定义于 {home}）？模块级别和类级别的调用不算。"},
                    hint=H_FUNCS, evidence=ev, steps={"en": [f"`{q}` in {p}: `{s}`" for p, q, s in st], "zh": [f"{p} 中的 `{q}`：`{s}`" for p, q, s in st]}, target=n)
    return None


def t_signature(ix, rng):
    names = [n for n in sorted(ix.defs) if ix.unique_def(n) and ix.unique_def(n)[1][3] in ("function", "method")]; rng.shuffle(names)
    for n in names:
        p, (_, node, qual, kind) = ix.unique_def(n); a = node.args; k = len(a.posonlyargs + a.args + a.kwonlyargs)
        if k - (kind == "method") < 2 or n.startswith("test"): continue
        gold = f"{n}({ast.unparse(a)})" + (f" -> {ast.unparse(node.returns)}" if node.returns else "")
        if len(gold) > 300 or "\n" in gold: continue
        return dict(gold=gold, q={"en": f"What is the full signature of the {kind} `{n}`" + (" (including `self` or `cls` if present)" if kind == "method" else "") + "?", "zh": f"{'方法' if kind == 'method' else '函数'} `{n}` 的完整签名是什么" + ("（包括 `self` 或 `cls`，如果有）" if kind == "method" else "") + "？"},
                    hint=H_SIG, evidence=[(p, *_span(ix.info[p], node))], steps={"en": [f"`{qual}` is defined in {p}"], "zh": [f"`{qual}` 定义在 {p}"]}, target=n)
    return None


def t_importers(ix, rng):
    cands = [("mod", p) for p in sorted(ix.info) if not p.endswith("__init__.py") and "/" in p]
    ext = sorted({x[0].split(".")[0] for f in ix.info.values() for x in f.imports if not x[1] and x[0]}); cands += [("ext", x) for x in ext if x != "__future__"]; rng.shuffle(cands)
    for kind, y in cands:
        im = ix.importers(y) if kind == "mod" else ix.external_importers(y)
        if not im or not SET_RANGE[0] <= len(im) <= SET_RANGE[1] or (kind == "ext" and len(im) > 0.7 * len(ix.info)): continue
        q = {"en": f"Which files directly import the module defined in {y}" if kind == "mod" else f"Which files import the package `{y}` or something from it", "zh": f"哪些文件直接导入了 {y} 这个模块" if kind == "mod" else f"哪些文件导入了 `{y}` 包或其中的内容"}
        q = {"en": q["en"] + " (at any place in the file, with any form of import statement)?", "zh": q["zh"] + "（文件中任何位置、任何形式的 import 语句都算）？"}
        st = [(p, ix.info[p].lines[n.lineno - 1].strip()[:120]) for p, n in sorted(im.items())]
        return dict(gold=", ".join(sorted(im)), q=q, hint=H_PATHS, evidence=[(p, *_span(ix.info[p], n)) for p, n in sorted(im.items())],
                    steps={"en": [f"{p}: `{s}`" for p, s in st], "zh": [f"{p}：`{s}`" for p, s in st]}, target=y)
    return None


def _parts(node):
    """Identifiers and constants that a completion of this statement has to get right."""
    out = set()
    for x in ast.walk(node):
        if isinstance(x, ast.Name): out.add(x.id)
        elif isinstance(x, ast.Attribute): out.add(x.attr)
        elif isinstance(x, ast.keyword) and x.arg: out.add(x.arg)
        elif isinstance(x, ast.Constant) and not isinstance(x.value, (bool, type(None))): out.add(str(x.value))
    return out


def t_next_line(ix, rng):
    """The file is cut right before a one-line statement that uses something defined in another file. Every identifier and constant of the
    line must occur in what remains visible, and the line itself must not occur anywhere else."""
    import builtins
    cands = []
    for p in sorted(ix.info):
        f = ix.info[p]
        for name, node, qual, kind in f.defs:
            if kind not in ("function", "method"): continue
            for i, s in enumerate(node.body):
                if i and s.lineno == getattr(s, "end_lineno", 0) and isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return)) and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)): cands.append((p, qual, node, s))
    rng.shuffle(cands); alltext = "\n".join(ix.files.values())
    for p, qual, node, s in cands[:400]:
        f = ix.info[p]; gold = f.lines[s.lineno - 1].strip()
        if not 14 <= len(gold) <= 160 or ";" in gold or alltext.count(gold) != 1: continue
        first = min([node.lineno] + [d.lineno for d in node.decorator_list]); head = "\n".join(f.lines[first - 1:s.lineno - 1]); hw = set(re.findall(r"\w+", head)); parts = _parts(s)
        cross = [x for x in sorted(parts) if x not in hw and x not in dir(builtins) and ix.unique_def(x) and ix.unique_def(x)[0] != p]
        if not cross: continue
        kept = "\n".join(f.lines[:s.lineno - 1]); shown = {q: (kept if q == p else t) for q, t in ix.files.items()}; words = "\n".join(shown.values())
        if not all(x in words for x in parts) or s.lineno - first < 2: continue
        x = cross[0]; dp, d = ix.unique_def(x); off = len("\n".join(f.lines[:first - 1])) + (1 if first > 1 else 0)
        return dict(gold=gold, files=shown, evidence=[(dp, *_span(ix.info[dp], d[1])), (p, off, len(f.lines[first - 1]))], hint=H_LINE, target=x,
                    q={"en": f"The file {p} is cut off in the middle of `{qual}`. This is the beginning of that function:\n```python\n{head}\n```\nWhat is the next line of code?", "zh": f"文件 {p} 在 `{qual}` 中间被截断。该函数的开头如下：\n```python\n{head}\n```\n下一行代码是什么？"},
                    steps={"en": [f"the line uses `{x}`, defined in {dp}: `{ix.info[dp].lines[d[1].lineno - 1].strip()[:120]}`"], "zh": [f"该行用到 {dp} 中定义的 `{x}`：`{ix.info[dp].lines[d[1].lineno - 1].strip()[:120]}`"]})
    return None


BUILD = {"repo_define": t_define, "repo_callers": t_callers, "repo_signature": t_signature, "repo_importers": t_importers, "repo_next_line": t_next_line}


# ---------------------------------------------------------------- instances
def usable(files):
    """[(path, text)]: no control strings, no blanks in paths, no duplicate paths, no empty or huge files."""
    out, seen = [], set()
    for f in files:
        p = re.sub(r"^(?:\./|/)+", "", f["path"]); t = f["text"].replace("\r\n", "\n").strip("\n")
        if not t.strip() or len(t) > 200_000 or p in seen or re.search(r"[\s,]", p) or CONTROL.search(t) or "\x00" in t: continue
        seen.add(p); out.append((p, t))
    return out


def choose_files(rng, repos, target, count, style):
    """Random files of the first repository up to the target length; further repositories (each under its own top folder) fill the rest."""
    out, room = [], target; many = len(repos) > 1
    for k, files in enumerate(repos):
        fs = list(files); rng.shuffle(fs)
        for p, t in fs:
            p = f"repo_{k + 1}/{p}" if many else p; c = count(STYLES[style](p, t))
            if c <= room: out.append((p, t)); room -= c
        if room < 0.05 * target: break
    rng.shuffle(out); return out


def generate(seed, repo, task, target=16000, lang="en", count=None, extra=(), question_pos="end", style=None, tries=4):
    """One instance about `repo` ({"id", "files"}) or None. extra: other repositories used to fill up to the target length (tasks are then
    asked about everything shown). Without extra the context is at most as long as the repository."""
    count = count or make_counter(); repos = [usable(r["files"]) for r in [repo] + list(extra)]
    for k in range(tries):
        rng = random.Random(f"repo/{task}/{repo['id']}/{seed}/{k}"); st = style or rng.choice(sorted(STYLES))
        files = choose_files(rng, repos, target - 250, count, st)
        if len(files) < 3: return None
        t = BUILD[task](RepoIndex(files), rng)
        if not t: continue
        files = [(p, t["files"][p]) for p, _ in files] if "files" in t else files
        files = [(p, x) for p, x in files if x.strip()]; context, start = render_files(files, st); qp = question_pos if question_pos != "mix" else rng.choice(["end", "end", "end", "start"])
        prompt, off = build_prompt(rng, lang, context, t["q"][lang], t["hint"][lang], qp); ev = []
        for p, a, ln in t["evidence"]:
            s = off + start[p] + a; assert "\n" not in prompt[s:s + ln], "evidence offset"; ev.append(dict(path=p, start=s, end=s + ln, rel=round(s / len(prompt), 4), needed=True))
        rid = re.sub(r"[^\w.-]+", "_", str(repo["id"]))
        meta = dict(target=t["target"], target_tokens=target, tokens=count(prompt), n_files=len(files), n_repos=1 + len(extra), repo=str(repo["id"]), style=st, question_pos=qp, evidence=sorted(ev, key=lambda x: x["start"]), seed=seed, attempt=k)
        return dict(id=f"{task}-{rid}-{seed}", task=task, lang=lang, prompt=prompt, gold=t["gold"], steps=t["steps"][lang], meta=meta)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); add_output_args(ap)
    ap.add_argument("--repos", help="jsonl of {id, files}"); ap.add_argument("--dump", nargs="*", help="text files, one concatenated repository each")
    ap.add_argument("--header_regex", default=HEADER_RE["banner"], help="multi-line regex with a group `path` that matches one file header of --dump files")
    ap.add_argument("--tasks", default=",".join(TASKS)); ap.add_argument("--per_repo", type=int, default=4); ap.add_argument("--lengths", default="8000,16000,32000,64000,128000")
    ap.add_argument("--join_small", type=int, default=0, help="add up to this many other repositories of the same split when the repository is shorter than the target")
    ap.add_argument("--all_repos", action="store_true", help="ignore the split of the repository id (only for tests)"); a = ap.parse_args()
    if not a.out_chat and not a.out_pool: ap.error("give --out_chat and / or --out_pool")
    if not a.repos and not a.dump: ap.error("give --repos or --dump")
    rows = [json.loads(x) for x in open(a.repos, encoding="utf-8")] if a.repos else [dict(id=p.split("/")[-1], files=split_dump(open(p, encoding="utf-8", errors="replace").read(), a.header_regex)) for p in a.dump]
    rows = [r for r in rows if a.all_repos or repo_split(r["id"]) == a.split]; count = make_counter(); w = Writer(a.out_chat, a.out_pool, a.derivation); st = defaultdict(int); i = 0
    for ri, r in enumerate(rows):
        size = sum(len(f["text"]) for f in r["files"]) / 3.6
        for _ in range(a.per_repo):
            seed = instance_seed(a.split, a.seed, i); i += 1; rng = random.Random(f"repo_plan/{seed}"); task = rng.choice(a.tasks.split(",")); target = rng.choice([int(x) for x in a.lengths.split(",")])
            extra = rng.sample([x for j, x in enumerate(rows) if j != ri], min(a.join_small, len(rows) - 1)) if a.join_small and size < target else []
            inst = generate(seed, r, task, target, rng.choice(a.langs.split(",")), count, extra, a.question_pos)
            if inst is None: st["none_" + task] += 1; continue
            inst["meta"]["split"] = a.split; w.add(inst); st[task] += 1
    w.close(); print(json.dumps(dict(repos=len(rows), **st)), file=sys.stdout)


if __name__ == "__main__":
    main()
