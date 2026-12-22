#!/usr/bin/env python3
"""families.py: builders of the core (answer-relevant) modules of each code-trace family.

A builder gets a Build object (random generator, package name, difficulty) and fills in: modules, the query, the question in both languages,
the evidence (code pieces the answer depends on) and wrong answers that a shortcut would give. Every evidence piece has, where possible, a
mutation: replacing `old` by `new` must change the answer. gen_code_trace.py executes these mutants, so the number of necessary pieces of
information (meta.hops_effective) is measured, not assumed. The same builders with another package name produce the near-duplicate distractors."""
import re

from codelib import ADJS, NOUNS, VARS, VERBS, WORDS, SUBDIRS, KEYWORDS, Module, camel, make_doc, pick_name


class Build:
    def __init__(self, rng, pkg, hops, entities):
        self.rng = rng; self.pkg = pkg; self.hops = hops; self.entities = entities
        self.mods = []; self.paths = set(); self.funcs = set(); self.classes = set(); self.consts = set()
        self.evidence = []            # dict(mod, snippet, old, new, need)
        self.shortcuts = []           # answers of plausible wrong readings; the gold must differ from all of them
        self.expected = None          # gold computed by the builder itself, when it can (cross-check of the execution)
        self.steps = None             # derivation lines {lang: [..]}, or None: taken from the execution trace
        self.trace = []; self.hidden = []       # hidden: calls not shown in the derivation
        self.query = {}; self.question = {}; self.hint = {}; self.kind = ""; self.answer_type = "value"

    # names
    def fn(self, *verbs):
        return pick_name(self.rng, self.funcs, lambda: f"{self.rng.choice(verbs or VERBS)}_{self.rng.choice(NOUNS)}")

    def cls(self, noun=None):
        return pick_name(self.rng, self.classes, lambda: camel(self.rng.choice(ADJS), noun or self.rng.choice(NOUNS)))

    def const(self):
        return pick_name(self.rng, self.consts, lambda: f"{self.rng.choice(ADJS)}_{self.rng.choice(NOUNS)}".upper())

    def mod(self, stem=None, sub=None):
        """New module of the package under a free path."""
        rng = self.rng; used = set(self.paths)

        def make():
            s = stem or rng.choice([lambda: rng.choice(NOUNS), lambda: f"{rng.choice(ADJS)}_{rng.choice(NOUNS)}"])()
            if s in KEYWORDS: s += "_data"
            d = sub if sub is not None else rng.choice([""] + SUBDIRS)
            return "/".join(x for x in (self.pkg, d, s) if x)
        base = pick_name(rng, used, make); self.paths.add(base)
        m = Module(base + ".py", make_doc(rng)); m.used = _Reserved(self.funcs, self.classes, self.consts); self.mods.append(m); return m

    def ev(self, mod, snippet, old=None, new=None, need=True):
        """need=False: context worth pointing at (e.g. the merge function), not counted as a hop."""
        self.evidence.append(dict(mod=mod, snippet=snippet.strip("\n"), old=old, new=new, need=need))


class _Reserved(set):
    """Per-module set of used names that also refuses the names of the package's core definitions."""
    def __init__(self, *others): super().__init__(); self.others = others
    def __contains__(self, x): return super().__contains__(x) or any(x in o for o in self.others)


VALUE_HINT = {"en": "Give exactly the value Python would produce (no quotes around strings), nothing else on that line.",
              "zh": "只写 Python 实际得到的值（字符串不加引号），该行不要写其他内容。"}
NAME_HINT = {"en": "Give only the bare name, without module path or parentheses.", "zh": "只写名称本身，不带模块路径和括号。"}
LIST_HINT = {"en": "Give the names separated by commas; the order does not matter.", "zh": "用逗号分隔各个名称，顺序不限。"}


# ---------------------------------------------------------------- 1. value tracing through a call chain
def _op(b, m, v, kind):
    """One arithmetic step on variable v. -> (constant block or None, body lines, final expression, mutation (old, new))."""
    r = b.rng
    if kind == "scale":
        a, c = b.const(), b.const(); f, o = r.randint(2, 3), r.randint(3, 40)
        return f"{a} = {f}\n{c} = {o}", [], f"{v} * {a} + {c}", (f"{c} = {o}", f"{c} = {o + 1}")
    if kind == "table":
        a = b.const(); xs = r.sample(range(3, 60), r.randint(3, 6)); s = f"{a} = [{', '.join(map(str, xs))}]"
        return s, [], f"{v} + {a}[{v} % len({a})]", (s, f"{a} = [{', '.join(str(x + 1) for x in xs)}]")
    if kind == "weights":
        a = b.const(); ks = r.sample(WORDS, r.randint(4, 6)); ws = [r.randint(2, 30) for _ in ks]; cut = sorted(ws)[len(ws) // 2 - 1]
        body = "\n".join(f'    "{k}": {w},' for k, w in zip(ks, ws)); s = f"{a} = {{\n{body}\n}}"; big = max(range(len(ws)), key=lambda i: ws[i])
        return s, [f"extra = sum(w for w in {a}.values() if w > {cut})"], f"{v} + extra", (f'"{ks[big]}": {ws[big]}', f'"{ks[big]}": {ws[big] + 1}')
    if kind == "branch":
        a = b.const(); lim = r.randint(20, 200); x, y = r.sample(range(3, 45), 2)
        return f"{a} = {lim}", [f"if {v} > {a}:", f"    {v} -= {x}", "else:", f"    {v} += {y}"], v, None
    if kind == "label":
        a = b.const(); w = "-".join(r.sample(WORDS, 2)); k = r.randint(2, 5)
        return f'{a} = "{w}"', [], f"{v} + {k} * len({a})", (f'"{w}"', f'"{w}s"')
    if kind == "steps":
        a = b.const(); xs = r.sample(range(2, 50), r.randint(3, 5)); s = f"{a} = ({', '.join(map(str, xs))})"
        return s, [f"for i, step in enumerate({a}):", f"    {v} += step if i % 2 == 0 else -step"], v, (s, f"{a} = ({xs[0] + 1}, {', '.join(map(str, xs[1:]))})")
    if kind == "lots":
        a, c = b.const(), b.const(); lot, fee = r.randint(4, 9), r.randint(2, 7)
        return f"{a} = {lot}\n{c} = {fee}", [], f"{v} + {v} // {a} * {c}", (f"{c} = {fee}", f"{c} = {fee + 1}")
    if kind == "dataclass":
        c, a = b.cls(), b.const(); m.imp("from dataclasses import dataclass"); fl, rt = r.randint(2, 20), r.randint(21, 45); g = r.randint(3, 20)
        return f"@dataclass(frozen=True)\nclass {c}:\n    floor: int\n    rate: int = {rt}\n    grace: int = {g}\n\n\n{a} = {c}(floor={fl})", [], f"{v} - {a}.floor + {a}.rate", (f"rate: int = {rt}", f"rate: int = {rt + 1}")
    raise KeyError(kind)


def call_chain(b):
    """f1 -> f2 -> ... -> fh, each in its own file, each changing the number with its own constants, tables, defaults or shared settings."""
    r = b.rng; h = b.hops; kinds = ["table", "weights", "branch", "label", "steps", "lots", "dataclass", "settings", "default", "default"]
    seq = [r.choice(kinds) for _ in range(h)]
    for i in r.sample(range(h), min(h, r.choice([0, 1, 1, 2]))): seq[i] = "scale"
    settings = None; prev = None; start = r.randint(11, 97)
    if "settings" in seq:
        settings = b.mod(r.choice(["settings", "options", "params"])); sname = b.const(); rows = {}
    for i in reversed(range(h)):                      # the innermost function is written first
        kind = seq[i]; m = b.mod(); f = b.fn(); v = r.choice(VARS); sig = v; const = None; lines = []; mut = None; override = None
        if kind == "settings":
            key = pick_name(r, rows.setdefault("_used", set()), lambda: f"{r.choice(ADJS)}_{r.choice(NOUNS)}"); val = r.randint(3, 60); rows[key] = val
            m.imp(f"from {settings.name} import {sname}"); expr = f'{v} + {sname}["{key}"]["{(fld := r.choice(["charge", "step", "bonus"]))}"]'
            rows[key] = (fld, val)
        elif kind == "default":
            k, d, o = r.choice(["step", "margin", "extra"]), r.randint(3, 30), r.randint(31, 60); mult = r.randint(1, 3)
            sig = f"{v}, {k}={d}"; expr = f"{v} + {k}" if mult == 1 else f"{v} + {mult} * {k}"
            if i > 0 and r.random() < 0.5: override = (k, o)                   # the caller overrides the default
            else: mut = (f"{k}={d}", f"{k}={d + 1}")
        else: const, lines, expr, mut = _op(b, m, v, kind)
        body = [f"def {f}({sig}):"]
        if r.random() < 0.6: body.append(f'    """{r.choice(["Adjust", "Correct", "Update"])} the {v} for the {r.choice(NOUNS)}."""')
        if prev:
            pm, pf, po = prev; m.imp(f"from {pm.name} import {pf}"); kw = f", {po[0]}={po[1]}" if po else ""
            if r.random() < 0.35:                    # change the argument first, then call
                body += ["    " + s for s in lines]; body.append(f"    return {pf}({expr}{kw})")
            else:
                body.append(f"    {v} = {pf}({v}{kw})"); body += ["    " + s for s in lines]; body.append(f"    return {expr}")
            if po: b.ev(m, f"{po[0]}={po[1]}", f"{po[0]}={po[1]}", f"{po[0]}={po[1] + 1}", need=False)
        else:
            body += ["    " + s for s in lines]; body.append(f"    return {expr}")
        text = "\n".join(body)
        if const: m.add(const)
        m.add(text)
        if kind == "settings":
            b.ev(m, text, f'["{key}"]["{fld}"]', f'["{key}"]["{fld}"] + 1'); b.ev(settings, f'"{key}": {{"{fld}": {val}', need=False)
        elif mut and mut[0] in text: b.ev(m, text, *mut)
        elif mut: b.ev(m, text, *mut); b.ev(m, const, need=False)
        elif override: b.ev(m, text, f"return {expr}" if f"return {expr}" in text else expr, f"return {expr} + 1" if f"return {expr}" in text else f"{expr} + 1")
        else:                                         # branch: change both arms
            t2 = re.sub(r"(    \w+ [-+]= )(\d+)", lambda x: x.group(1) + str(int(x.group(2)) + 1), text)
            b.ev(m, text, text, t2); b.ev(m, const, need=False)
        prev = (m, f, override); b.trace.append(f)
    if settings:
        rows.pop("_used"); items = list(rows.items())
        for _ in range(r.randint(3, 6)): items.append((f"{r.choice(ADJS)}_{r.choice(NOUNS)}_{r.randint(2, 9)}", (r.choice(["charge", "step", "bonus"]), r.randint(3, 60))))
        r.shuffle(items)
        settings.add(f"{sname} = {{\n" + "\n".join(f'    "{k}": {{"{fl}": {val}, "active": {r.random() < 0.6}}},' for k, (fl, val) in items) + "\n}")
    m, f, _ = prev
    if r.random() < 0.4:                              # printed report line on top of the chain
        mm = b.mod(r.choice(["main", "cli", "run", "report"]), ""); g = b.fn("print", "show", "report"); mm.imp(f"from {m.name} import {f}"); w = r.choice(WORDS)
        fmt = r.choice([f'f"{w}: {{result}}"', f'f"[{w}] total={{result:05d}}"', f'f"{w}/{{result}}/{{result % 7}}"'])
        text = f"def {g}(start={start}):\n    result = {f}(start)\n    print({fmt})"
        mm.add(text); b.ev(mm, text, "result = ", "result = 1 + ")
        b.kind = "print"; b.query = dict(setup=[f"from {mm.name} import {g}"], expr=f"{g}()", mode="print")
        b.question = {"en": f"What does the call `{mm.name}.{g}()` print?", "zh": f"调用 `{mm.name}.{g}()` 会打印出什么？"}
        b.shortcuts = [fmt[2:-1].replace("{result:05d}", f"{start:05d}").replace("{result % 7}", str(start % 7)).replace("{result}", str(start))]
        b.trace.append(g); b.hidden.append(g)
    else:
        b.kind = "value"; b.query = dict(setup=[f"from {m.name} import {f}"], expr=f"{f}({start})", mode="eval")
        b.question = {"en": f"What value does `{m.name}.{f}({start})` return?", "zh": f"`{m.name}.{f}({start})` 的返回值是多少？"}
        b.shortcuts = [str(start)]
    b.hint = VALUE_HINT


# ---------------------------------------------------------------- 2. method resolution in a class hierarchy
def method_resolution(b):
    """A chain of h+1.. classes, one per file: hard overrides, super() calls, a hook and a class attribute redefined on the way, maybe a mixin."""
    r = b.rng; n = b.hops + r.randint(1, 2) if b.hops < 8 else b.hops + 1; noun = r.choice(NOUNS)
    classes = [camel(noun)] + [b.cls(noun) for _ in range(n - 1)]; b.classes.add(classes[0])
    main, hook, label = b.fn("evaluate", "estimate", "collect", "derive"), r.choice(["unit_cost", "base_rate", "step_size"]), r.choice(["prefix", "label", "code"])
    other = b.fn("close", "submit", "dispatch", "archive"); attr = b.const(); which = r.random() < 0.35
    hard = r.randint(0, max(0, n - 1 - b.hops)) if not which else r.randint(0, 1)              # `main` starts here; the levels below it are irrelevant
    size = r.randint(3, 12)
    supers = [i for i in range(hard + 1, n)]; keep = set(r.sample(supers, max(1, min(len(supers), b.hops - 2)))) if supers else set()
    hook_at = sorted({0} | set(r.sample(range(1, n), r.randint(1, min(2, n - 1))))); label_at = sorted({0} | set(r.sample(range(1, n), 1)))
    attr_at = sorted({0} | set(r.sample(range(1, n), r.randint(0, min(2, n - 1)))))
    definer = r.randint(1, n - 2) if n > 2 else 0; other_at = {0, definer} | {i for i in range(1, definer) if r.random() < 0.5}
    mixin_at = r.randint(1, n - 1) if r.random() < 0.4 else None; mix = None
    if mixin_at is not None:
        mix = b.cls("mixin"); mm = b.mod(); mixval = r.randint(3, 30)
        msrc = f"class {mix}:\n    \"\"\"Optional behaviour for {noun} classes.\"\"\"\n\n    def {hook}(self):\n        return {mixval}"; mm.add(msrc)
    mods = []; seen_words = r.sample(WORDS, n)
    for i, c in enumerate(classes):
        m = b.mod(); mods.append(m); parts = []; bases = ""
        if i: bases = f"({classes[i - 1]})"; m.imp(f"from {mods[i - 1].name} import {classes[i - 1]}")
        if i and i == mixin_at: bases = f"({mix}, {classes[i - 1]})"; m.imp(f"from {mm.name} import {mix}")
        head = f"class {c}{bases}:"; doc = f'    """{r.choice(["Rules", "Behaviour", "Defaults"])} for {re.sub("(?<!^)(?=[A-Z])", " ", c).lower()} objects."""'
        if i in attr_at: parts.append(("attr", f"    {attr} = {r.randint(2, 25)}"))
        if i == 0: parts.append(("init", f"    def __init__(self, size={size}):\n        self.size = size\n        self.notes = []"))
        if i in hook_at: parts.append(("hook", f"    def {hook}(self):\n        return {r.choice([f'self.{attr} + {r.randint(1, 20)}', str(r.randint(3, 40))])}"))
        if i in label_at: parts.append(("label", f'    def {label}(self):\n        return "{seen_words[i]}"'))
        if i == hard or i == 0: parts.append(("main", f"    def {main}(self):\n        return self.size * self.{hook}() + {r.randint(2, 50)}"))
        elif i in keep:
            e = r.choice([f"super().{main}() + {r.randint(3, 60)}", f"super().{main}() + self.{hook}()", f"super().{main}() - self.{attr}", f"2 * super().{main}() - {r.randint(3, 60)}"])
            parts.append(("main", f"    def {main}(self):\n        return {e}"))
        elif i < hard and r.random() < 0.6: parts.append(("main", f"    def {main}(self):\n        return super().{main}() + {r.randint(3, 60)}"))
        if i in other_at: parts.append(("other", f'    def {other}(self):\n        self.notes.append("{r.choice(WORDS)}")\n        return len(self.notes)'))
        if i == 0: parts.append(("describe", f'    def describe(self):\n        return f"{{self.{label}()}}-{{self.{main}()}}"'))
        if r.random() < 0.6 or not parts: parts.append(("own", f"    def {pick_name(r, b.funcs, lambda: 'is_' + r.choice(ADJS) + '_' + r.choice(NOUNS))}(self, value={r.randint(1, 9)}):\n        return self.size > value"))
        fixed = [p for p in parts if p[0] in ("attr", "init")]; rest = [p for p in parts if p[0] not in ("attr", "init")]; r.shuffle(rest); parts = fixed + rest
        src = head + "\n" + doc + "\n" + ("" if parts[0][0] == "attr" else "\n") + "\n\n".join(p[1] for p in parts); m.add(src)
        mods[i].parts = dict(parts); mods[i].head = head
    leaf = classes[-1]; lm = mods[-1]
    if which:
        b.kind = "which"; b.answer_type = "name"; b.hint = NAME_HINT
        b.query = dict(setup=[f"from {lm.name} import {leaf}"], expr=f'next(c.__name__ for c in {leaf}.__mro__ if "{other}" in vars(c))', mode="eval")
        b.question = {"en": f"An object is created with `{lm.name}.{leaf}()` and its method `{other}()` is called. Which class contains the definition of `{other}` that runs?",
                      "zh": f"用 `{lm.name}.{leaf}()` 创建一个对象并调用它的 `{other}()` 方法。实际执行的 `{other}` 定义在哪个类里？"}
        for i in range(definer + 1, n): b.ev(mods[i], mods[i].head, mods[i].head, mods[i].head + f"\n    def {other}(self):\n        return 0\n")
        b.ev(mods[definer], mods[definer].parts["other"], f"def {other}(", f"def {other}_old("); b.expected = classes[definer]
        b.shortcuts = [leaf, classes[0]]
        b.steps = {"en": [f"`{classes[i]}` ({mods[i].path}) does not define `{other}`; its base class is `{classes[i - 1]}`" for i in range(n - 1, definer, -1)] + [f"`{classes[definer]}` ({mods[definer].path}) defines `{other}`, so this version runs"],
                   "zh": [f"`{classes[i]}`（{mods[i].path}）没有定义 `{other}`，父类是 `{classes[i - 1]}`" for i in range(n - 1, definer, -1)] + [f"`{classes[definer]}`（{mods[definer].path}）定义了 `{other}`，因此执行的是这一版"]}
        if mix: b.steps["en"].insert(0, f"The mixin `{mix}` ({mm.path}) does not define `{other}`"); b.steps["zh"].insert(0, f"混入类 `{mix}`（{mm.path}）没有定义 `{other}`")
        return
    text_q = r.random() < 0.4; call = "describe" if text_q else main; arg = r.choice(["", str(r.randint(4, 15))])
    b.kind = "describe" if text_q else "value"; b.hint = VALUE_HINT
    b.query = dict(setup=[f"from {lm.name} import {leaf}"], expr=f"{leaf}({arg}).{call}()", mode="eval")
    b.question = {"en": f"What does `{lm.name}.{leaf}({arg}).{call}()` return?", "zh": f"`{lm.name}.{leaf}({arg}).{call}()` 返回什么？"}
    for i in range(n):
        p = mods[i].parts
        if "main" in p and i >= hard:
            line = p["main"].split("return ")[1]; b.ev(mods[i], p["main"], p["main"], p["main"].replace("return " + line, "return 1 + " + line))
    if mix and mixin_at > hook_at[-1]: b.ev(mm, msrc.split("\n\n")[1], f"return {mixval}", f"return {mixval + 1}")
    else:
        p = mods[hook_at[-1]].parts["hook"]; b.ev(mods[hook_at[-1]], p, p, p.replace("return ", "return 1 + "))
    p = mods[attr_at[-1]].parts["attr"]; b.ev(mods[attr_at[-1]], p, p, p + "1")           # may be unused: found out by the mutation run
    if text_q:
        p = mods[label_at[-1]].parts["label"]; b.ev(mods[label_at[-1]], p, p, p[:-1] + 's"')
    for i in range(n): b.ev(mods[i], mods[i].head, need=False)
    b.trace = [main, hook, label]


# ---------------------------------------------------------------- 3. configuration with layered overrides
def config_layers(b):
    """h settings files merged in the order that another file gives for the environment; None means `keep the lower value`."""
    r = b.rng; h = max(2, b.hops); n = h + r.randint(0, 2); envs = r.sample(["production", "staging", "preview", "canary", "sandbox", "edge", "nightly"], 3)
    sections = r.sample(["cache", "queue", "retry", "storage", "gateway", "mailer", "search", "worker", "billing"], 5); fields = r.sample(["size", "limit", "ttl", "slots", "window", "burst", "timeout", "depth"], 6)
    allkeys = [(s, f) for s in sections for f in fields]; r.shuffle(allkeys); K = max(2, min(4, h - 1)) if h > 2 else 2
    keys = allkeys[:K]; words = r.sample(WORDS, n); layers = [w for w in words]; active = layers[:h]; idle = layers[h:]; r.shuffle(active)
    vals = {l: {} for l in layers}; winner = {}; tops = r.sample(range(1, h), min(K, h - 1)); tops += [r.randrange(1, h) if h > 2 else 0 for _ in range(K - len(tops))]
    for k, t in zip(keys, tops):
        winner[k] = t; vals[active[0]][k] = r.randint(3, 40)
        for i in range(1, h):
            if i == t: vals[active[i]][k] = r.randint(3, 40)
            elif i < t and r.random() < 0.6: vals[active[i]][k] = r.randint(3, 40)
            elif i > t and r.random() < 0.4: vals[active[i]][k] = None
        for l in idle: vals[l][k] = r.randint(3, 40)
    for l in layers:
        for k in r.sample(allkeys[K:], min(len(allkeys) - K, r.randint(4, 9) + b.entities // 4)): vals[l].setdefault(k, r.randint(2, 90))
    lm = {}
    for l in layers:
        m = b.mod(f"{l}_settings", "layers"); lm[l] = m; tree = {}
        for (s, f), v in vals[l].items(): tree.setdefault(s, []).append((f, v))
        rows = []
        for s in r.sample(sorted(tree), len(tree)):
            fs = tree[s]; r.shuffle(fs); rows.append(f'    "{s}": {{{", ".join(chr(34) + f + chr(34) + ": " + str(v) for f, v in fs)}}},')
        m.add("SETTINGS = {\n" + "\n".join(rows) + "\n}")
    om = b.mod("environments"); env = envs[0]; orders = {env: active}
    for e in envs[1:]: orders[e] = [active[0]] + r.sample(layers[1:] if layers[0] == active[0] else [x for x in layers if x != active[0]], min(n - 1, r.randint(1, n - 1)))
    olines = {e: f'    "{e}": [{", ".join(chr(34) + x + chr(34) for x in o)}],' for e, o in orders.items()}
    om.add("# Later layers win over earlier ones.\nLAYER_ORDER = {\n" + "\n".join(olines[e] for e in r.sample(envs, 3)) + "\n}")
    load, merge = b.fn("load", "resolve", "build"), b.fn("merge", "overlay", "combine"); m = b.mod("loader")
    for l in r.sample(layers, n): m.imp(f"from {lm[l].name} import SETTINGS as {l}")
    m.imp(f"from {om.name} import LAYER_ORDER"); m.add("LAYERS = {\n" + "\n".join(f'    "{l}": {l},' for l in sorted(layers)) + "\n}")
    mtext = f'def {merge}(base, extra):\n    """Copy of base updated with extra; a value of None keeps what base already has."""\n    out = dict(base)\n    for key, value in extra.items():\n        if isinstance(value, dict):\n            out[key] = {merge}(out.get(key, {{}}), value)\n        elif value is not None:\n            out[key] = value\n    return out'
    m.add(mtext, f"def {load}(env):\n    settings = {{}}\n    for name in LAYER_ORDER[env]:\n        settings = {merge}(settings, LAYERS[name])\n    return settings")
    um = b.mod(); use = b.fn("describe", "plan", "size"); um.imp(f"from {m.name} import {load}"); acc = [f'cfg["{s}"]["{f}"]' for s, f in keys]
    if r.random() < 0.5:
        w = r.choice(WORDS); sep = r.choice(["/", "x", ":", "-"]); body = f'return f"{w}{sep}' + sep.join("{" + a.replace('"', "'") + "}" for a in acc) + '"'
        form = lambda vs: w + sep + sep.join(map(str, vs)); b.kind = "text"
    else:
        c = r.randint(2, 30); body = "return " + f"{acc[0]} * {acc[1]}" + "".join(" + " + a for a in acc[2:]) + f" + {c}"
        form = lambda vs: str(vs[0] * vs[1] + sum(vs[2:]) + c); b.kind = "number"
    utext = f"def {use}(env):\n    cfg = {load}(env)\n    {body}"; um.add(utext)
    right = [vals[active[winner[k]]][k] for k in keys]; b.expected = form(right)
    b.shortcuts = [form([vals[active[0]][k] for k in keys])] + [form([vals[l][k] if vals[l].get(k) is not None else vals[active[0]][k] for k in keys]) for l in layers if h > 2 or l != active[1]]
    b.query = dict(setup=[f"from {um.name} import {use}"], expr=f'{use}("{env}")', mode="eval"); b.hint = VALUE_HINT
    b.question = {"en": f'What does `{um.name}.{use}("{env}")` return?', "zh": f'`{um.name}.{use}("{env}")` 返回什么？'}
    for k in keys:
        l = active[winner[k]]; line = next(x for x in lm[l].text().split("\n") if x.startswith(f'    "{k[0]}": ')); v = vals[l][k]
        b.ev(lm[l], line, line, line.replace(f'"{k[1]}": {v}', f'"{k[1]}": {v + 50}'))
        for i in range(winner[k] + 1, h):              # every later layer has to be checked: it must not override the key
            l2 = active[i]; t = lm[l2].text(); s = f'    "{k[0]}": {{'
            if s in t:
                line = next(x for x in t.split("\n") if x.startswith(s)); old = f'"{k[1]}": None'
                b.ev(lm[l2], line, line, line.replace(old, f'"{k[1]}": 77') if old in line else line.replace("{", f'{{"{k[1]}": 77, ', 1))
            else: b.ev(lm[l2], "SETTINGS = {", "SETTINGS = {", f'SETTINGS = {{\n    "{k[0]}": {{"{k[1]}": 77}},')
    b.ev(om, olines[env], olines[env], olines[env].replace(f'"{active[winner[keys[0]]]}"', f'"{active[0]}"')); b.ev(m, mtext, need=False); b.ev(um, utext, need=False)
    b.query["probes"] = [f'__import__("{m.name}", fromlist=["x"]).{load}("{env}")["{s}"]["{f}"]' for s, f in keys]; b.probe_values = [str(v) for v in right]
    b.steps = {"en": [f"{om.path}: the layers of `{env}` are applied in the order " + ", ".join(active)] + [f"`{s}.{f}` = {v}, last set (not None) by {lm[active[winner[(s, f)]]].path}" for (s, f), v in zip(keys, right)] + [f"{um.path} combines them into {b.expected}"],
               "zh": [f"{om.path}：`{env}` 的各层按顺序生效：" + "、".join(active)] + [f"`{s}.{f}` = {v}，最后一次有效赋值在 {lm[active[winner[(s, f)]]].path}" for (s, f), v in zip(keys, right)] + [f"{um.path} 把它们组合成 {b.expected}"]}


# ---------------------------------------------------------------- 4. object state after a sequence of operations
class _Store:
    """Mirror of the generated store class, used to write the derivation and to cross-check the execution."""
    def __init__(self, cap): self.cap = cap; self.q = {}; self.log = []
    def level(self, n): return self.q.get(n, 0)
    def set(self, n, v): self.q[n] = min(v, self.cap.get(n, self.cap["default"]))
    def add(self, n, k): self.log.append(dict(self.q)); self.set(n, self.level(n) + k)
    def take(self, n, k): self.log.append(dict(self.q)); g = min(k, self.level(n)); self.q[n] = self.level(n) - g; return g
    def move(self, a, c, k): self.log.append(dict(self.q)); g = min(k, self.level(a)); self.q[a] = self.level(a) - g; self.set(c, self.level(c) + g)
    def undo(self):
        if self.log: self.q = self.log.pop()


def object_state(b):
    """A store class (capacity limits, partial withdrawal, undo) driven by h stage functions in h files; a pipeline file gives their order."""
    r = b.rng; h = max(2, b.hops); items = r.sample(WORDS, max(3, min(8, b.entities))); target = items[0]
    lm = b.mod(r.choice(["limits", "capacity"])); cname = b.const(); cap = {i: r.randint(90, 260) for i in r.sample(items, len(items) // 2)}; cap["default"] = r.randint(120, 300)
    lm.add(f"{cname} = {{\n" + "\n".join(f'    "{k}": {v},' for k, v in cap.items()) + "\n}")
    sm = b.mod(r.choice(["store", "stockroom", "inventory"])); C = b.cls(); sm.imp(f"from {lm.name} import {cname}")
    ctext = f'''class {C}:
    """Quantities by name, with capacity limits and one-step undo of every operation."""

    def __init__(self):
        self.quantities = {{}}
        self.history = []

    def _set(self, name, quantity):
        self.quantities[name] = min(quantity, {cname}.get(name, {cname}["default"]))

    def level(self, name):
        return self.quantities.get(name, 0)

    def add(self, name, quantity):
        self.history.append(dict(self.quantities))
        self._set(name, self.level(name) + quantity)

    def take(self, name, quantity):
        """Remove at most what is there and return the amount removed."""
        self.history.append(dict(self.quantities))
        got = min(quantity, self.level(name))
        self.quantities[name] = self.level(name) - got
        return got

    def move(self, source, target, quantity):
        self.history.append(dict(self.quantities))
        got = min(quantity, self.level(source))
        self.quantities[source] = self.level(source) - got
        self._set(target, self.level(target) + got)

    def undo(self):
        if self.history:
            self.quantities = self.history.pop()

    def summary(self, names):
        return ", ".join(f"{{name}}={{self.level(name)}}" for name in names)'''
    sm.add(ctext); st = _Store(cap); stages = []; b.steps = {"en": [], "zh": []}
    for i in range(h):
        m = b.mod(); f = b.fn(); lines = []; ops = []; k_ops = r.randint(2, 4)
        hot = r.randrange(k_ops)                      # this operation certainly touches the target
        for j in range(k_ops):
            q = r.randint(4, 48); o = r.choice(items[1:]); n = target if j == hot else r.choice(items)
            kind = r.choice(["add", "add", "add", "take", "move", "loop", "undo", "relay"]) if i or j else "add"
            if j == hot and kind == "undo": kind = "add"
            if j == hot and kind == "take" and st.level(target) == 0: kind = "add"
            if kind == "loop":
                pair = [n, r.choice([x for x in items if x != n])]; r.shuffle(pair); lines.append(f'    for name in ("{pair[0]}", "{pair[1]}"):\n        store.add(name, {q})')
                for x in pair: st.add(x, q)
            elif kind == "move":
                a, c = (n, r.choice([x for x in items if x != n])) if r.random() < 0.4 else (r.choice([x for x in items if x != n]), n)
                lines.append(f'    store.move("{a}", "{c}", {q})'); st.move(a, c, q)
            elif kind == "relay":                     # uses the amount really taken
                c = r.choice([x for x in items if x != n]); lines.append(f'    got = store.take("{c}", {q})\n    store.add("{n}", got + {(e := r.randint(1, 9))})'); g = st.take(c, q); st.add(n, g + e)
            elif kind == "undo": lines.append("    store.undo()"); st.undo()
            else: lines.append(f'    store.{kind}("{n}", {q})'); getattr(st, kind)(n, q)
            if j == hot: ops.append(lines[-1])
        text = f"def {f}(store):\n" + (f'    """{r.choice(["Morning", "Evening", "Weekly", "Corrective"])} {r.choice(NOUNS)} step."""\n' if r.random() < 0.6 else "") + "\n".join(lines)
        m.add(text); num = re.findall(r"\d+", ops[0])[-1]; b.ev(m, text, ops[0], ops[0][::-1].replace(num[::-1], str(max(1, int(num) - 3))[::-1], 1)[::-1]); stages.append((m, f))
        b.steps["en"].append(f"after `{f}` ({m.path}): {target} = {st.level(target)}"); b.steps["zh"].append(f"执行 `{f}`（{m.path}）之后：{target} = {st.level(target)}")
    dead = []
    for _ in range(r.randint(1, 2)):                  # stage functions that the pipeline does not use
        m = b.mod(); f = b.fn(); m.add(f'def {f}(store):\n    store.add("{target}", {r.randint(5, 60)})\n    store.take("{r.choice(items)}", {r.randint(5, 60)})'); dead.append((m, f))
    pm = b.mod(r.choice(["pipeline", "schedule_plan", "sequence"])); go = b.fn("replay", "run", "execute"); pm.imp(f"from {sm.name} import {C}")
    for m, f in r.sample(stages + dead[:1], len(stages + dead[:1])): pm.imp(f"from {m.name} import {f}")
    seq = "STAGES = [\n" + "\n".join(f"    {f}," for _, f in stages) + "\n]"
    pm.add(seq, f"def {go}():\n    store = {C}()\n    for stage in STAGES:\n        stage(store)\n    return store")
    b.ev(pm, seq, need=False); b.ev(sm, ctext, need=False); b.ev(lm, lm.blocks[0], need=False); b.hint = VALUE_HINT
    if r.random() < 0.6:
        b.kind = "level"; expr = f'{go}().level("{target}")'; b.expected = str(st.level(target))
    else:
        o = r.sample(items[1:], 1) + [target]; r.shuffle(o); b.kind = "summary"; expr = f'{go}().summary(["{o[0]}", "{o[1]}"])'; b.expected = ", ".join(f"{x}={st.level(x)}" for x in o)
    b.query = dict(setup=[f"from {pm.name} import {go}"], expr=expr, mode="eval")
    b.question = {"en": f"What does `{pm.name}.{expr}` return?", "zh": f"`{pm.name}.{expr}` 返回什么？"}


# ---------------------------------------------------------------- 5. aggregation over a registry filled from many files
def registry_aggregate(b):
    """Plugins registered by decorators in many files; some files are never imported, some entries are switched off, some use the default cost."""
    r = b.rng; nf = max(2, b.hops) + r.randint(0, 2); kinds = r.sample(["export", "import", "audit", "notify", "transform", "archive", "render"], 3); kind = kinds[0]
    rm = b.mod(r.choice(["registry", "catalog"])); reg = b.fn("register", "declare"); dflt = r.randint(4, 15); E = b.cls(); rm.imp("from dataclasses import dataclass")
    rm.add("ENTRIES = {}", f"@dataclass\nclass {E}:\n    name: str\n    kind: str\n    cost: int = {dflt}\n    enabled: bool = True",
           f'def {reg}(name, kind, **options):\n    """Decorator that adds a function to the catalogue."""\n    def wrap(func):\n        ENTRIES[name] = {E}(name, kind, **options)\n        return func\n    return wrap',
           "def disable(name):\n    ENTRIES[name].enabled = False")
    used = set(); rows = []; pmods = []; total = max(b.entities, nf * 2, 8)
    owner = [i for i in range(nf)] * 1                # every file gets at least one entry of the kind in question
    plan = [(i, kind) for i in owner] + [(r.randrange(nf), r.choice([kind, kinds[1], kinds[2]])) for _ in range(total - nf)]
    for i in range(nf): pmods.append(b.mod(None, "plugins"))
    def entry(m, k, live):
        nm = pick_name(r, used, lambda: f"{r.choice(WORDS)}_{r.choice(NOUNS)}"); cost = r.randint(16, 95) if r.random() < 0.8 else None
        off = r.random() < 0.08 and cost is None; opts = (f", cost={cost}" if cost is not None else "") + (", enabled=False" if off else "")
        deco = f'@{reg}("{nm}", kind="{k}"{opts})'; f = pick_name(r, m.used, lambda: f"{r.choice(VERBS)}_{r.choice(NOUNS)}")
        m.add(deco + "\n" + r.choice([f"def {f}(rows):\n    return [row for row in rows if row]", f"def {f}(rows, limit={r.randint(5, 80)}):\n    return rows[:limit]", f'def {f}(rows):\n    return {{"count": len(rows), "source": "{r.choice(WORDS)}"}}']))
        return dict(name=nm, kind=k, cost=dflt if cost is None else cost, on=not off, deco=deco, mod=m, live=live)
    r.shuffle(plan)
    for i, k in plan: pmods[i].imp(f"from {rm.name} import {reg}"); rows.append(entry(pmods[i], k, True))
    dead = b.mod(None, "plugins"); dead.imp(f"from {rm.name} import {reg}")       # never imported by the bootstrap module
    for _ in range(r.randint(1, 3)): rows.append(entry(dead, kind, False))
    bm = b.mod(r.choice(["bootstrap", "startup"])); bm.imp(f"from {rm.name} import ENTRIES, disable")
    for m in r.sample(pmods, nf): bm.imp(f"import {m.name}")
    cand = [x for x in rows if x["live"] and x["kind"] == kind and x["on"]]; offs = r.sample(cand, min(len(cand) // 4, 2)); others = [x for x in rows if x["live"] and x["kind"] != kind]
    olist = offs + r.sample(others, min(1, len(others))); r.shuffle(olist)
    for x in offs: x["on"] = False
    if olist: bm.add("\n".join(f'disable("{x["name"]}")' for x in olist))
    q = r.choice(["total", "total", "heaviest", "names", "count"]); fn = {"total": "total_cost", "heaviest": "most_expensive", "names": "active_names", "count": "count_active"}[q]
    bodies = {"total": 'return sum(e.cost for e in ENTRIES.values() if e.kind == kind and e.enabled)', "heaviest": "active = [e for e in ENTRIES.values() if e.kind == kind and e.enabled]\n    return max(active, key=lambda e: (e.cost, e.name)).name",
              "names": 'return sorted(e.name for e in ENTRIES.values() if e.kind == kind and e.enabled)', "count": 'return sum(1 for e in ENTRIES.values() if e.kind == kind and e.enabled)'}
    ftext = f"def {fn}(kind):\n    {bodies[q]}"; bm.add(ftext)
    act = [x for x in rows if x["live"] and x["kind"] == kind and x["on"]]
    b.expected = {"total": str(sum(x["cost"] for x in act)), "count": str(len(act)), "names": ", ".join(sorted(x["name"] for x in act)), "heaviest": max(act, key=lambda x: (x["cost"], x["name"]))["name"] if act else ""}[q]
    allk = [x for x in rows if x["kind"] == kind]
    b.shortcuts = {"total": [str(sum(x["cost"] for x in allk)), str(sum(x["cost"] for x in allk if x["live"]))], "count": [str(len(allk)), str(len([x for x in allk if x["live"]]))],
                   "names": [", ".join(sorted(x["name"] for x in allk))], "heaviest": []}[q] if len(act) < len(allk) else []
    for x in rows:
        if x["kind"] != kind or not x["live"]: continue
        d = x["deco"]
        if not x["on"]: b.ev(x["mod"], d, need=False); continue
        if q in ("total", "heaviest"): new = re.sub(r", cost=\d+", "", d)[:-1] + (", cost=999)" if x["name"] != b.expected else ", cost=0)")
        else: new = d.replace(f'kind="{kind}"', 'kind="none"')
        b.ev(x["mod"], d, d, new)
    for x in offs: s = f'disable("{x["name"]}")'; b.ev(bm, s, s, "pass")
    b.ev(rm, f"    cost: int = {dflt}", need=False); b.ev(bm, ftext, need=False)
    b.kind = q; b.answer_type = {"names": "set", "heaviest": "name"}.get(q, "value"); b.hint = {"names": LIST_HINT, "heaviest": VALUE_HINT}.get(q, VALUE_HINT)
    b.query = dict(setup=[f"import {bm.name}"], expr=f'{bm.name}.{fn}("{kind}")', mode="eval")
    b.question = {"en": f'In a fresh interpreter only `{bm.name}` is imported. What does `{bm.name}.{fn}("{kind}")` return?', "zh": f'在新的解释器中只导入 `{bm.name}`。`{bm.name}.{fn}("{kind}")` 返回什么？'}
    lst = [f"{x['name']} ({x['cost']}, {x['mod'].path})" for x in act]; off = [x["name"] for x in allk if x["live"] and not x["on"]]
    b.steps = {"en": [f"active `{kind}` entries: " + "; ".join(lst)] + ([f"switched off: {', '.join(off)}"] if off else []) + [f"{dead.path} is never imported, so its entries do not count"],
               "zh": [f"生效的 `{kind}` 条目：" + "；".join(lst)] + ([f"被关闭的：{'、'.join(off)}"] if off else []) + [f"{dead.path} 从未被导入，其中的条目不计入"]}


# ---------------------------------------------------------------- 6. which function raises
def which_raises(b):
    """Validation steps in separate files change a number and compare it with limits kept in another file; exactly one of them raises."""
    r = b.rng; s = max(1, b.hops - 1); n = s + 1 + r.randint(0, max(2, b.hops)); v0 = v = r.randint(40, 200)
    lm = b.mod(r.choice(["limits", "thresholds", "policy"])); lname = b.const(); em = b.mod(r.choice(["errors", "failures"])); keys = set(); lim = []; steps = []
    excs = [pick_name(r, b.classes, lambda: camel(r.choice(ADJS), r.choice(NOUNS)) + "Error") for _ in range(n)]; em.add(*[f"class {x}(Exception):\n    pass" for x in excs]); b.steps = {"en": [], "zh": []}
    chain = r.random() < 0.5; fs = [b.fn("check", "verify", "validate", "inspect", "approve") for _ in range(n)]; mods = [b.mod() for _ in range(n)]
    for i in range(n):
        d = r.choice([x for x in range(-25, 40) if x]); v += d; key = pick_name(r, keys, lambda: f"{r.choice(['max', 'min'])}_{r.choice(ADJS)}_{r.choice(NOUNS)}"); up = key.startswith("max")
        fails = i == s or (i > s and r.random() < 0.6); gap = r.randint(1, 35); L = v - gap if up == fails else v + gap
        tight = v - 1 if up else v + 1; loose = v + 9999 if up else -9999; var = r.choice(["amount", "level", "score", "load"])
        lim.append((key, L)); m = mods[i]; m.imp(f"from {lm.name} import {lname}", f"from {em.name} import {excs[i]}")
        text = f"def {fs[i]}({var}):\n    {var} {'+' if d > 0 else '-'}= {abs(d)}\n    if {var} {'>' if up else '<'} {lname}[\"{key}\"]:\n        raise {excs[i]}(f\"{r.choice(WORDS)} {{{var}}}\")\n    return "
        if chain and i + 1 < n: text += f"{fs[i + 1]}({var})"; m.imp(f"from {mods[i + 1].name} import {fs[i + 1]}")
        else: text += var
        m.add(text)
        if i <= s:
            b.ev(lm, f'    "{key}": {L},', f'"{key}": {L}', f'"{key}": {loose if i == s else tight}'); b.ev(m, text, need=False); cmp_ = (">" if up else "<")
            b.steps["en"].append(f"`{fs[i]}` ({m.path}): value {v}, " + (f"{v} {cmp_} {L} is true, so it raises {excs[i]}" if i == s else f"{v} {cmp_} {L} is false, passes"))
            b.steps["zh"].append(f"`{fs[i]}`（{m.path}）：值为 {v}，" + (f"{v} {cmp_} {L} 成立，抛出 {excs[i]}" if i == s else f"{v} {cmp_} {L} 不成立，通过"))
    r.shuffle(lim)
    lm.add(f"{lname} = {{\n" + "\n".join(f'    "{k}": {x},' for k, x in lim) + "\n}")
    pm = b.mod(r.choice(["intake", "gate", "approval"])); go = b.fn("submit", "process", "admit")
    if chain: pm.imp(f"from {mods[0].name} import {fs[0]}"); t = f"def {go}(value):\n    return {{\"accepted\": {fs[0]}(value)}}"
    else:
        for m, f in r.sample(list(zip(mods, fs)), n): pm.imp(f"from {m.name} import {f}")
        t = "CHECKS = (\n" + "\n".join(f"    {f}," for f in fs) + f"\n)\n\n\ndef {go}(value):\n    for check in CHECKS:\n        value = check(value)\n    return {{\"accepted\": value}}"
    pm.add(t); b.ev(pm, t, need=False); q = r.random() < 0.7; b.kind = "function" if q else "exception"; b.answer_type = "name"; b.hint = NAME_HINT
    b.expected = fs[s] if q else excs[s]; b.query = dict(setup=[f"from {pm.name} import {go}"], expr=f"{go}({v0})", mode="raises" if q else "exception")
    b.question = {"en": f"The call `{pm.name}.{go}({v0})` ends with an exception. " + ("Which function executes the `raise` statement?" if q else "What is the class name of that exception?"),
                  "zh": f"调用 `{pm.name}.{go}({v0})` 会以异常结束。" + ("是哪个函数执行了 `raise` 语句？" if q else "这个异常的类名是什么？")}


FAMILIES = {"call_chain": call_chain, "method_resolution": method_resolution, "config_layers": config_layers,
            "object_state": object_state, "registry_aggregate": registry_aggregate, "which_raises": which_raises}
