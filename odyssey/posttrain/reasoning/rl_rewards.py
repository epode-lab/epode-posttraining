#!/usr/bin/env python3
"""rl_rewards.py: rewards and group advantages for GRPO-style training with verifiable rewards (standard library only).

Drop-in use in engine/pt_rl.py:  rw = rewards(rows, texts, stopped, k); adv, used = advantages(rw, k, algo, adv_clip, neg_scale, keep, texts)
With composite rewards the trainer must take its ok_rate / solved statistics from rewards(..., details=True) (Sample.correct), not from the rewards.
Differences from the functions there:
  rewards     returns composite rewards instead of 0/1, scores only the text after the think block, runs code tests one by one in a harness that a
              reply cannot pass by exiting early (pt_rl._run_code only looks at the exit code, so sys.exit(0) in a reply counts as solved);
              rewards(..., cfg=BINARY) gives back the plain 0/1 reward (verified, stopped, no loop).
  advantages  same positional arguments and results; with the defaults the numbers are identical for "grpo" and "rft". New: algo "mean", "loo" and
              "rank", a floor for the standard deviation, a choice for groups whose rewards are all equal, unequal group sizes, and answers without
              a reward (None: verification failed for technical reasons), which get weight 0 and do not enter the group statistics.
Use sd_floor (about 0.25) with composite rewards: dividing by the raw deviation turns a group of all-correct answers that differ only by a 0.02 length
cost into full-size advantages. 0/1 groups of up to 16 answers have a deviation of at least 0.242, so the floor hardly changes them."""
from __future__ import annotations
import json, math, os, secrets, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from think_eval import answer_part, extract, score
from think_format import est_tokens, loops, validate


# ---------------------------------------------------------------------------------------------------------------- running code
# The harness reads its job from stdin, so the nonce that marks a genuine result is not in a file or argument the solution can read. Every top-level
# assert or call statement of the tests is one test. This is protection against accidental passes, not a security sandbox.
_HARNESS = r'''
import ast, io, json, os, sys, types
job = json.loads(sys.stdin.read()); real = os.fdopen(os.dup(1), "w"); sys.stdout = sys.stderr = io.StringIO(); sys.stdin = io.StringIO("")
ok = n = 0; mod = types.ModuleType("solution"); sys.modules["solution"] = mod; ns = mod.__dict__
try: tests = ast.parse(job["tests"]).body
except SyntaxError: tests = []
is_test = lambda s: isinstance(s, ast.Assert) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call))
n = sum(map(is_test, tests))
try: exec(compile(job["code"], "solution.py", "exec"), ns); alive = True
except BaseException: alive = False
if alive:
    for s in tests:
        try: exec(compile(ast.Module([s], []), "tests.py", "exec"), ns); ok += is_test(s)
        except BaseException: pass
real.write(job["nonce"] + " %d %d\n" % (ok, n)); real.flush(); os._exit(0)
'''


def run_tests(code, tests, timeout=10):
    """-> (tests passed, tests in total). (0, max(total, 1)) after a crash, timeout or early exit."""
    import ast
    try: total = sum(isinstance(s, ast.Assert) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)) for s in ast.parse(tests).body)
    except (SyntaxError, ValueError): total = 0
    nonce = secrets.token_hex(16); fail = (0, max(total, 1))
    if not total or not code.strip(): return fail
    try:
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-I", "-c", _HARNESS], input=json.dumps(dict(code=code, tests=tests, nonce=nonce)), capture_output=True, text=True, timeout=timeout, cwd=d)
    except (subprocess.TimeoutExpired, OSError, UnicodeError): return fail
    for l in r.stdout.splitlines():
        p = l.split()
        if len(p) == 3 and p[0] == nonce and int(p[2]) == total: return int(p[1]), total
    return fail


# ---------------------------------------------------------------------------------------------------------------- reward terms
@dataclass
class Sample:
    """One answer as the reward terms see it. correct is the verifier's verdict on the answer part; share is the part of code tests passed."""
    text: str
    stopped: bool
    correct: bool
    mode: str = "direct"
    kind: str = "math"
    n_tok: int | None = None
    share: float | None = None
    errors: list = field(default_factory=list)              # format errors for the mode (filled by reward_of when empty)


@dataclass
class RewardConfig:
    """Weights of the terms. correct counts only when the answer passes the gates (ended naturally, no loop, valid format). The side terms must stay
    small enough that every counted-correct answer beats every other one; __post_init__ checks it."""
    correct: float = 1.0
    partial: float = 0.3                                   # x share of tests passed, for code that is not fully correct
    stopped: float = 0.05
    no_loop: float = 0.05
    format: float = 0.05
    length: float = 0.1                                    # largest cost, reached at length_span x budget above the budget
    length_span: float = 1.0
    length_only_correct: bool = True                       # no reward for giving up early in groups where nothing is correct
    gates: tuple = ("stopped", "no_loop", "format")
    budgets: dict = field(default_factory=lambda: {("math", "think"): 1200, ("code", "think"): 1200, ("mc", "think"): 700, ("exact", "think"): 1000, ("if", "think"): 1000,
                                                   ("math", "direct"): 400, ("code", "direct"): 500, ("mc", "direct"): 60, ("exact", "direct"): 150, ("if", "direct"): 700})
    default_budget: int = 1000

    def __post_init__(s):
        side = dict(stopped=s.stopped, no_loop=s.no_loop, format=s.format)
        if min(s.correct, s.partial, s.length, s.length_span, *side.values()) < 0 or s.length_span == 0: raise ValueError("weights must be >= 0 and length_span > 0")
        if set(s.gates) - set(side): raise ValueError(f"unknown gates {set(s.gates) - set(side)}")
        floor = s.correct + sum(v for k, v in side.items() if k in s.gates) - s.length
        # Best answer that is not counted correct: a wrong one with every side term and nearly all tests, or a right one that fails one gate.
        rival = max(s.partial + sum(side.values()), 0)
        if floor <= rival: raise ValueError(f"a counted-correct answer ({floor:.3f}) must beat any other ({rival:.3f}): lower partial, length or the side terms")


BINARY = RewardConfig(partial=0, stopped=0, no_loop=0, format=0, length=0, gates=("stopped", "no_loop"))


def length_cost(n_tok, budget, span=1.0):
    """0 up to the budget, then linear to 1 at budget x (1 + span)."""
    return min(1.0, max(0.0, n_tok / budget - 1.0) / span)


TERMS = {                                                  # name -> fn(sample, cfg) in [0, 1]; cfg.<name> is its weight, length is subtracted
    "stopped": lambda s, c: float(bool(s.stopped)),
    "no_loop": lambda s, c: float(bool(s.text.strip()) and not loops(s.text)),
    "format": lambda s, c: float(not s.errors),
    "length": lambda s, c: length_cost(s.n_tok if s.n_tok is not None else est_tokens(s.text), c.budgets.get((s.kind, s.mode), c.default_budget), c.length_span),
}


def reward_of(s, cfg=None, extra=None):
    """-> (reward, parts: weighted value of every term). extra: {name: (weight, fn(sample, cfg))} adds further terms."""
    cfg = cfg or RewardConfig()
    if not s.errors: s.errors = validate(s.text, s.mode)
    v = {k: f(s, cfg) for k, f in TERMS.items()}
    passed = bool(s.correct) and all(v[g] == 1.0 for g in cfg.gates)
    parts = {k: getattr(cfg, k) * v[k] for k in ("stopped", "no_loop", "format")}
    parts["correct"] = cfg.correct if passed else 0.0
    # Partial credit needs the same gates; a fully correct answer that fails a gate gets none (its share is 1).
    parts["partial"] = cfg.partial * s.share if s.share is not None and not s.correct and all(v[g] == 1.0 for g in cfg.gates) else 0.0
    parts["length"] = -cfg.length * v["length"] if passed or not cfg.length_only_correct else 0.0
    for k, (w, f) in (extra or {}).items(): parts[k] = w * f(s, cfg)
    return sum(parts.values()), parts


def default_verify(row, reply):
    """Verdict on the answer part of a reply -> (correct, share of tests or None). Kinds math, mc, exact ("gold") and code ("tests")."""
    if row["kind"] == "code":
        x = extract("code", reply); p, n = run_tests(x, row["tests"]) if x else (0, 1); return p == n, p / n
    if row["kind"] in ("math", "mc", "exact"): return score(row["kind"], reply, row["gold"]), None
    raise ValueError(f"no built-in verifier for kind {row['kind']!r}: pass verify=")


def rewards(rows, texts, stopped, k, modes=None, n_toks=None, verify=None, cfg=None, extra=None, workers=16, details=False):
    """rows: problems; texts, stopped (and n_toks): k answers per problem, flat. modes: one per problem (default: row["mode"] or "direct").
    verify(row, reply) -> bool | (bool, share): e.g. for kind "if" lambda r, t: if_round.follows(r, answer_part(t)). Empty, looping and
    unfinished answers are not verified when they are gated. Code is verified in threads, all else in the calling thread (math_verify uses
    signals). -> list of rewards, or (rewards, samples, parts) with details=True."""
    cfg = cfg or RewardConfig(); verify = verify or default_verify
    if len(texts) != len(rows) * k or len(stopped) != len(texts): raise ValueError("texts and stopped must hold k entries per problem")
    S = [Sample(t, bool(stopped[n]), False, (modes[n // k] if modes else rows[n // k].get("mode", "direct")), rows[n // k]["kind"], n_toks[n] if n_toks else None) for n, t in enumerate(texts)]
    todo = []
    for n, s in enumerate(S):
        s.errors = validate(s.text, s.mode)
        gate = dict(stopped=s.stopped, no_loop=not loops(s.text), format=not s.errors)
        if answer_part(s.text) and all(gate[g] for g in cfg.gates): todo.append(n)
    def put(n, r): S[n].correct, S[n].share = (bool(r[0]), r[1]) if isinstance(r, tuple) else (bool(r), None)
    code = [n for n in todo if S[n].kind == "code"]
    if code:
        with ThreadPoolExecutor(min(workers, len(code), 4 * (os.cpu_count() or 4))) as ex:
            for n, r in zip(code, ex.map(lambda n: verify(rows[n // k], texts[n]), code)): put(n, r)
    for n in todo:
        if S[n].kind != "code": put(n, verify(rows[n // k], texts[n]))
    out = [reward_of(s, cfg, extra) for s in S]; rw = [r for r, _ in out]
    return (rw, S, [p for _, p in out]) if details else rw


# ---------------------------------------------------------------------------------------------------------------- advantages
ALGOS = ("grpo", "mean", "loo", "rank", "rft"); EQUAL = ("skip", "global", "keep_best")
EPS = 1e-6


def _groups(rw, k):
    """k: common group size or a list of sizes -> [(start, size)]"""
    sizes = [k] * (len(rw) // k) if isinstance(k, int) else list(k)
    if sum(sizes) != len(rw) or any(z < 1 for z in sizes): raise ValueError(f"group sizes do not add up to the {len(rw)} rewards")
    out, s = [], 0
    for z in sizes: out.append((s, z)); s += z
    return out


def _mean_sd(r):
    m = sum(r) / len(r); return m, (sum((x - m) ** 2 for x in r) / len(r)) ** 0.5


def advantages(rw, k, algo="grpo", adv_clip=3.0, neg_scale=1.0, keep=2, texts=None, *, sd_floor=0.0, equal="skip", equal_scale=0.25, best=1.0):
    """-> (weight per answer, 0 = not used; number of groups that contribute). r: rewards of one group, m: their mean, n: their number.
      grpo  (r - m) / max(population sd, sd_floor)
      mean  r - m                                         loo   r - mean of the OTHER answers = (r - m) n / (n - 1), REINFORCE leave-one-out
      rank  average rank mapped to [-1, 1] (ties share it): only the order counts, robust against outliers and reward scale
      rft   weight 1 for the `keep` shortest distinct answers with a reward > 0 (with composite rewards pass the 0/1 verdicts instead)
    Then: clip to +-adv_clip (0 or None: no clipping), then multiply negative values by neg_scale. After clipping or with neg_scale != 1 a group no
    longer sums to 0. Groups whose rewards are all equal (always true for a single answer) carry no signal:
      skip       weight 0 (as in pt_rl)
      global     equal_scale x (r - batch mean) / batch sd, clipped likewise: solved problems are reinforced, failed ones pushed down
      keep_best  weight equal_scale for groups at reward >= best (all correct), 0 for the rest"""
    if algo not in ALGOS: raise ValueError(f"algo must be one of {ALGOS}")
    if equal not in EQUAL: raise ValueError(f"equal must be one of {EQUAL}")
    if any(x is not None and not math.isfinite(x) for x in rw): raise ValueError("a reward is not finite")
    if algo == "rft" and texts is None: raise ValueError("rft needs the texts")
    clip = adv_clip if adv_clip else math.inf; adv = [0.0] * len(rw); used = 0
    known = [x for x in rw if x is not None]; gm, gs = _mean_sd(known) if known else (0.0, 0.0)
    def shape(a):
        a = max(-clip, min(clip, a)); return a if a > 0 else a * neg_scale
    for g, z in _groups(rw, k):
        idx = [i for i in range(g, g + z) if rw[i] is not None]
        if not idx: continue
        r = [rw[i] for i in idx]; n = len(r)
        if algo == "rft":
            seen = set()
            for i in sorted((i for i in idx if rw[i] > 0), key=lambda i: len(texts[i])):
                if texts[i] in seen or len(seen) >= keep: continue
                seen.add(texts[i]); adv[i] = 1.0
            used += bool(seen); continue
        m, sd = _mean_sd(r)
        if sd < EPS:
            if equal == "global" and gs >= EPS: a = [equal_scale * (x - gm) / gs for x in r]
            elif equal == "keep_best" and m >= best - EPS: a = [equal_scale] * n
            else: continue
            if abs(a[0]) < EPS: continue
        elif algo == "grpo": a = [(x - m) / max(sd, sd_floor) for x in r]
        elif algo == "mean": a = [x - m for x in r]
        elif algo == "loo": a = [(x - m) * n / (n - 1) for x in r]
        else: a = [(sum(y < x - EPS for y in r) - sum(y > x + EPS for y in r)) / (n - 1) for x in r]      # = (average rank - middle) / (n - 1) x 2
        for i, x in zip(idx, a): adv[i] = shape(x)
        used += any(adv[i] != 0.0 for i in idx)
    return adv, used


def diagnostics(rw, k, adv=None, best=1.0):
    """Health of a batch: signal (groups with unequal rewards), all_best / all_low (equal groups at reward >= best / below it), missing rewards and,
    given the advantages, ess = (sum |a|)^2 / sum a^2 (how many equally weighted answers the update is worth), the same over groups
    (ess_groups), and the share of negative mass."""
    G = _groups(rw, k); sig = hi = lo = 0
    for g, z in G:
        r = [x for x in rw[g:g + z] if x is not None]
        if not r: continue
        if max(r) - min(r) >= EPS: sig += 1
        elif r[0] >= best - EPS: hi += 1
        else: lo += 1
    known = [x for x in rw if x is not None]; N = max(1, len(G))
    d = dict(groups=len(G), signal=round(sig / N, 4), all_best=round(hi / N, 4), all_low=round(lo / N, 4), missing=len(rw) - len(known), mean_reward=round(sum(known) / max(1, len(known)), 4))
    if adv is not None:
        if len(adv) != len(rw): raise ValueError("adv and rw differ in length")
        ess = lambda w: sum(w) ** 2 / sum(x * x for x in w) if any(w) else 0.0
        a = [abs(x) for x in adv]; tot = sum(a); e = ess(a)
        d.update(used_answers=sum(x > 0 for x in a), ess=round(e, 2), ess_share=round(e / max(1, len(a)), 4), ess_groups=round(ess([sum(a[g:g + z]) for g, z in G]), 2),
                 negative_mass=round(sum(-x for x in adv if x < 0) / tot, 4) if tot else 0.0, max_abs=round(max(a, default=0.0), 4))
    return d
