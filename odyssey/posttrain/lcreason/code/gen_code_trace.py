#!/usr/bin/env python3
"""gen_code_trace.py: long-context code reasoning tasks whose answers come from executing a generated multi-file Python project.

One instance = core modules of one task family (families.py) + distractors (near-duplicates made by the same builders under other package names,
plausible filler modules, optionally files of real repositories), laid out so that the core files are spread over the whole context.
Accepted only if: the project runs, two interpreters with different hash seeds agree, every distractor module imports, the builder's own
prediction (where it has one) equals the executed value, the answer is not a shortcut answer, not a tiny number and not written in a core file
as a number, and at least max(2, 0.7 * hops) pieces of evidence are necessary, i.e. changing that piece alone changes the executed answer.

examples:
  python3 gen_code_trace.py --n 200 --lengths 8000,16000,32000 --split train --out_chat train.jsonl --out_pool pool.jsonl
  python3 gen_code_trace.py --n 100 --lengths 64000,128000 --split test --langs zh --out_pool dev_pool.jsonl --pad_repo repos.jsonl --pad_frac 0.4"""
import argparse
import json
import math
import random
import re
import sys
import time

from codelib import PKG_TAILS, PKG_WORDS, SUBDIRS, NOUNS, ADJS, KEYWORDS, filler_module, pick_name
from common import STYLES, CONTROL, Writer, add_output_args, build_prompt, instance_seed, make_counter, render_files
from families import FAMILIES, Build
import sandbox

TOL = 0.05                       # accepted relative length error (the target is reached much more closely when filler modules are used)


class Reject(Exception):
    pass


def _locate(text, ev):
    """(offset of the snippet, offset of the mutated part) inside the module text; Reject when either is not unique."""
    if text.count(ev["snippet"]) != 1: raise Reject("evidence snippet not unique")
    a = text.index(ev["snippet"]); m = None
    if ev["old"] is not None:
        k = ev["snippet"].find(ev["old"])
        if k >= 0: m = a + k
        elif text.count(ev["old"]) == 1: m = text.index(ev["old"])
        else: raise Reject("mutation site not unique")
    return a, m


def _necessary(b, files, gold):
    """Run one mutant of the core files per piece of evidence; mark ev["needed"]. An error also counts as a changed answer."""
    texts = dict(files); q = dict(b.query, trace=[], probes=[])
    for ev in b.evidence:
        ev["needed"] = None
        if not ev["need"] or ev["old"] is None: continue
        p = ev["mod"].path; t = texts[p]; _, m = _locate(t, ev); t2 = t[:m] + ev["new"] + t[m + len(ev["old"]):]
        if t2 == t: ev["needed"] = False; continue
        r = sandbox.run([(x, t2 if x == p else y) for x, y in files], q, both=False); ev["needed"] = not r["ok"] or r["value"] != gold
    return len({(e["mod"].path, e["snippet"]) for e in b.evidence if e["needed"]})


def _trace_steps(b, trace):
    """Derivation from the recorded calls, in the order in which they return."""
    en, zh, stack = [], [], []
    for ev, path, name, val in trace:
        if ev == "call": stack.append(val); continue
        args = ", ".join(f"{k}={v}" for k, v in stack.pop().items())
        if name in b.hidden: continue
        en.append(f"`{name}({args})` in {path} returns {val}"); zh.append(f"{path} 中的 `{name}({args})` 返回 {val}")
    return {"en": en[:40], "zh": zh[:40]}


def _guessable(gold, b, core_text):
    if gold in b.shortcuts or not gold.strip() or gold in ("True", "False", "None", "[]", "{}"): return True
    if re.fullmatch(r"-?\d+", gold):
        if b.kind == "count": return int(gold) < 5
        return abs(int(gold)) < 10 or len(gold) > 6 or re.search(rf"(?<![\w.]){re.escape(gold)}(?![\w.])", core_text) is not None
    return False


def _pad_files(rows):
    """Real files usable as padding, renamed under vendor/<k>/ (they are shown, never executed)."""
    out = []
    for k, row in enumerate(rows):
        for f in row["files"]:
            t = f["text"].strip("\n")
            if t and 200 < len(t) < 40000 and not CONTROL.search(t) and not re.search(r"\s", f["path"]): out.append((f"vendor/r{k:04d}/{f['path'].lstrip('./')}", t))
    return out


def _spread(rng, core, others):
    """Interleave: the j-th core file (random order) starts near (j + u) / K of the context; the others keep a random order around them."""
    core = list(core); others = list(others); rng.shuffle(core); rng.shuffle(others)
    total = sum(len(t) for _, t in core + others); K = len(core); want = [(j + rng.random()) / K * total for j in range(K)]
    out, pos, j = [], 0, 0
    for i in range(len(others) + 1):
        nxt = len(others[i][1]) if i < len(others) else math.inf
        while j < K and pos + nxt / 2 >= want[j]: out.append(core[j]); pos += len(core[j][1]); j += 1
        if i < len(others): out.append(others[i]); pos += nxt
    return out


def attempt(seed, k, family, hops, entities, target, lang, near_frac, pad, pad_frac, count, question_pos, style, ratio):
    rng = random.Random(f"code_trace/{family}/{seed}/{k}"); pkgs = set(); newpkg = lambda: pick_name(rng, pkgs, lambda: rng.choice(PKG_WORDS) + rng.choice(PKG_TAILS))
    b = Build(rng, newpkg(), hops, entities); FAMILIES[family](b)
    small = target is not None and target < 6000
    for m in b.mods: m.pad(rng, rng.choice([0, 0, 1] if small else [0, 1, 1, 2, 3]))
    core = [(m.path, m.text()) for m in b.mods]; ctext = "\n".join(t for _, t in core)
    for ev in b.evidence: _locate(ev["mod"].text(), ev)
    q = dict(b.query, trace=b.trace); r = sandbox.run(core, q)
    if not r["ok"]: raise Reject("core run failed: " + r["error"])
    gold = r["value"]
    if b.expected is not None and b.expected != gold: raise AssertionError(f"{family} seed {seed}/{k}: builder expects {b.expected!r}, execution gives {gold!r}")
    if getattr(b, "probe_values", None) not in (None, r["probes"]): raise AssertionError(f"{family} seed {seed}/{k}: probe values differ")
    if _guessable(gold, b, ctext): raise Reject("guessable")
    need = _necessary(b, core, gold)
    if need < max(2, math.ceil(0.7 * hops)): raise Reject("too few necessary pieces")

    # distractors until the target length is reached
    style = style or rng.choice(sorted(STYLES)); size = lambda p, t: count(t) + count(STYLES[style](p, ""))
    core_tok = sum(size(p, t) for p, t in core)
    ctok = sum(count(t) for _, t in core)
    if target is None: target = int(ctok / max(1e-6, 1 - ratio))
    question = b.question[lang]; probe, _ = build_prompt(random.Random(0), lang, "", question, b.hint[lang], question_pos)
    room = target - count(probe) - core_tok
    if room < -TOL * target: raise Reject("core longer than the target")
    others, paths, tail_seed = [], {p for p, _ in core}, rng.random(); near = 0; near_budget = near_frac * max(0, room); pad_budget = pad_frac * max(0, room) if pad else 0
    while near_budget > 0:
        fam = family if rng.random() < 0.6 else rng.choice(sorted(FAMILIES)); d = Build(rng, newpkg(), min(8, max(2, hops + rng.randint(-1, 1))), entities)
        FAMILIES[fam](d); fs = []
        for m in d.mods: m.pad(rng, rng.choice([0, 1, 1, 2])); fs.append((m.path, m.text()))
        c = sum(size(p, t) for p, t in fs)
        if c > near_budget: break
        others += fs; room -= c; near_budget -= c; near += len(fs); paths |= {p for p, _ in fs}
    executed = list(others)
    if pad_budget:
        for i in rng.sample(range(len(pad)), min(len(pad), 4000)):
            c = size(*pad[i])
            if c <= pad_budget: others.append(pad[i]); room -= c; pad_budget -= c
            if pad_budget < 400: break
    allp = [b.pkg] * 3 + sorted(pkgs); step = max(1, min(8, target // 4000))
    def free_path():
        def make():
            s = rng.choice(NOUNS) if rng.random() < 0.4 else f"{rng.choice(ADJS)}_{rng.choice(NOUNS)}"
            return "/".join(x for x in (rng.choice(allp), rng.choice([""] + SUBDIRS), s + ("_data" if s in KEYWORDS else "") + ".py") if x)
        return pick_name(rng, paths, make)
    fill, misses = [], 0
    while room > 60 and misses < 12:
        m = filler_module(rng, free_path(), max(1, min(rng.randint(2, 4 + step), int(room / 110)))); c = size(m.path, m.text())
        if c > room + max(40, 0.01 * target): misses += 1; continue
        fill.append((m.path, m.text())); room -= c
    executed += fill; others += fill
    files = _spread(rng, core, others); context, start = render_files(files, style)
    qp = question_pos if question_pos != "mix" else rng.choice(["end", "end", "end", "start"])
    prompt, off = build_prompt(rng, lang, context, question, b.hint[lang], qp); n = count(prompt)
    if abs(n - target) > TOL * target: raise Reject("length off target")
    if CONTROL.search(prompt): raise Reject("control string in the context")
    full = sandbox.run(core + executed, q, import_all=True, both=False, timeout=30)        # the whole project as shown (without vendor files)
    if not full["ok"]: raise Reject("full run failed: " + full["error"])
    if full["value"] != gold: raise Reject("distractors change the answer")

    evidence, seen = [], set()
    for ev in b.evidence:
        key = (ev["mod"].path, ev["snippet"])
        if key in seen: continue
        seen.add(key); s = off + start[ev["mod"].path] + ev["mod"].text().index(ev["snippet"]); e = s + len(ev["snippet"])
        assert prompt[s:e] == ev["snippet"], "evidence offset"
        evidence.append(dict(path=ev["mod"].path, start=s, end=e, rel=round(s / len(prompt), 4), needed=any(x["needed"] for x in b.evidence if (x["mod"].path, x["snippet"]) == key)))
    steps = b.steps or _trace_steps(b, r["trace"])
    meta = dict(family=family, question_kind=b.kind, answer_type=b.answer_type, hops=hops, hops_effective=need, entities=entities, target_tokens=target, tokens=n,
                n_files=len(files), n_core_files=len(core), n_near_files=near, distractor_ratio=round(1 - ctok / n, 4), style=style, question_pos=qp,
                evidence=sorted(evidence, key=lambda x: x["start"]), query={k: b.query[k] for k in ("setup", "expr", "mode")}, seed=seed, attempt=k)
    return dict(id=f"code_trace-{family}-{seed}", task="code_" + family, lang=lang, prompt=prompt, gold=gold, steps=steps[lang], meta=meta)


def generate(seed, family, hops=4, entities=10, target=8000, lang="en", near_frac=0.5, pad=None, pad_frac=0.0, count=None, question_pos="end", style=None,
             ratio=0.8, tries=60, stats=None):
    """One accepted instance (deterministic in all arguments) or None. target=None: the length follows from ratio = distractor share."""
    count = count or make_counter()
    for k in range(tries):
        try: inst = attempt(seed, k, family, hops, entities, target, lang, near_frac, pad, pad_frac, count, question_pos, style, ratio)
        except Reject as e:
            if stats is not None: key = str(e).split(":")[0]; stats[key] = stats.get(key, 0) + 1
            continue
        if stats is not None: stats["accepted"] = stats.get("accepted", 0) + 1
        return inst
    return None


def plan(seed, families, lengths, hops, entities, langs):
    """Difficulty knobs of one instance, drawn from its seed alone."""
    r = random.Random(f"code_trace_plan/{seed}"); t = r.choice(lengths); lo, hi = hops
    if t is not None and t < 6000: hi = max(lo, min(hi, 4 if t < 4500 else 5))              # a long chain does not fit into a short context
    return dict(family=r.choice(families), target=t, hops=r.randint(lo, hi), entities=r.randint(*entities), lang=r.choice(langs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); add_output_args(ap)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--lengths", default="8000,16000,32000,64000,128000", help="target prompt lengths in tokens; `ratio` = set by --distractor_ratio")
    ap.add_argument("--hops", default="2,8"); ap.add_argument("--entities", default="8,20"); ap.add_argument("--near_frac", type=float, default=0.5, help="share of the distractor text made by the task builders themselves (near-duplicates)")
    ap.add_argument("--distractor_ratio", type=float, default=0.8); ap.add_argument("--style", choices=list(STYLES))
    ap.add_argument("--pad_repo", help="jsonl of real repositories {id, files} used as extra padding"); ap.add_argument("--pad_frac", type=float, default=0.3)
    a = ap.parse_args()
    if not a.out_chat and not a.out_pool: ap.error("give --out_chat and / or --out_pool")
    fams = a.families.split(","); unknown = set(fams) - set(FAMILIES)
    if unknown: ap.error(f"unknown families: {sorted(unknown)}")
    lengths = [None if x == "ratio" else int(x) for x in a.lengths.split(",")]; pair = lambda s: tuple(int(x) for x in s.split(","))
    pad = _pad_files([json.loads(x) for x in open(a.pad_repo, encoding="utf-8")]) if a.pad_repo else None
    count = make_counter(); w = Writer(a.out_chat, a.out_pool, a.derivation); stats = {}; t0 = time.time(); done = 0
    for i in range(a.n):
        seed = instance_seed(a.split, a.seed, i); p = plan(seed, fams, lengths, pair(a.hops), pair(a.entities), a.langs.split(","))
        inst = generate(seed, near_frac=a.near_frac, pad=pad, pad_frac=a.pad_frac if pad else 0.0, count=count, question_pos=a.question_pos, style=a.style, ratio=a.distractor_ratio, stats=stats, **p)
        if inst is None: print(f"seed {seed}: no instance found for {p}", file=sys.stderr); continue
        inst["meta"]["split"] = a.split; w.add(inst); done += 1
    w.close(); sandbox.close_servers(); print(json.dumps(dict(written=done, seconds=round(time.time() - t0, 1), attempts=stats)))


if __name__ == "__main__":
    main()
