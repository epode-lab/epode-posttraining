#!/usr/bin/env python3
"""RULER (Hsieh et al. 2024) re-implemented for Saga: the 13 standard tasks, lengths counted in tok17 tokens.

Follows RULER's scripts/data/synthetic/{niah,variable_tracking,common_words_extraction,freq_words_extraction,qa}.py and
synthetic.yaml (templates, answer prefixes, tokens_to_generate, needle formats, haystack types, metrics
string_match_all / string_match_part). Differences, all forced by the brief or by what is installed:
  * "essay" haystack = public-domain Gutenberg books (longx_haystack), not Paul Graham essays;
  * RULER's wonderwords lists (adjective-noun keys, CWE words) -> real English words from the same Gutenberg pool;
  * the VT / CWE in-context example is the task template + answer prefix + gold (RULER strips the model template).
Length rule (RULER's): rendered prompt (chat layout, the longer of chat/base) + tokens_to_generate <= L.
The haystack size is searched once per (task, L) on sample 0, then every sample is checked and shrunk if needed.
"""
import math, string, sys, uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import Prompter, RAW, seeded, mean
from longx_haystack import Haystack, NOISE, word_pool

TEMPLATES = {
    "niah": {
        "template": "Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. "
                    "I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic "
                    "{type_needle_v} for {query} mentioned in the provided text?",
        "answer_prefix": " The special magic {type_needle_v} for {query} mentioned in the provided text are",
        "max_new": 128},
    "variable_tracking": {
        "template": "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\n"
                    "Question: Find all variables that are assigned the value {query} in the text above.",
        "answer_prefix": " Answer: According to the chain(s) of variable assignment in the text above, {num_v} variables "
                         "are assgined the value {query}, they are: ",
        "max_new": 30},
    "common_words_extraction": {
        "template": "Below is a numbered list of words. In these words, some appear more often than others. Memorize the "
                    "ones that appear most often.\n{context}\nQuestion: What are the 10 most common words in the above list?",
        "answer_prefix": " Answer: The top 10 words that appear most often in the list are:",
        "max_new": 120},
    "freq_words_extraction": {
        "template": "Read the following coded text and track the frequency of each coded word. Find the three most "
                    "frequently appeared coded words. {context}\nQuestion: Do not provide any explanation. Please ignore "
                    "the dots '....'. What are the three most frequently appeared words in the above coded text?",
        "answer_prefix": " Answer: According to the coded text above, the three most frequently appeared words are:",
        "max_new": 50},
    "qa": {
        "template": "Answer the question based on the given documents. Only give me the answer and do not output any "
                    "other words.\n\nThe following are given documents.\n\n{context}\n\nAnswer the question based on the "
                    "given documents. Only give me the answer and do not output any other words.\n\nQuestion: {query}",
        "answer_prefix": " Answer:",
        "max_new": 32},
}
NEEDLE = "One of the special magic {type_needle_v} for {key} is: {value}."
DOC_PROMPT = "Document {i}:\n{document}"
DEPTHS = [round(x * 100 / 39) for x in range(40)]          # np.round(np.linspace(0, 100, 40))

# synthetic.yaml (the 13 standard tasks)
TASKS = {
    "niah_single_1":   dict(kind="niah", haystack="noise", k="words", v="numbers", nk=1, nv=1, nq=1),
    "niah_single_2":   dict(kind="niah", haystack="essay", k="words", v="numbers", nk=1, nv=1, nq=1),
    "niah_single_3":   dict(kind="niah", haystack="essay", k="words", v="uuids", nk=1, nv=1, nq=1),
    "niah_multikey_1": dict(kind="niah", haystack="essay", k="words", v="numbers", nk=4, nv=1, nq=1),
    "niah_multikey_2": dict(kind="niah", haystack="needle", k="words", v="numbers", nk=1, nv=1, nq=1),
    "niah_multikey_3": dict(kind="niah", haystack="needle", k="uuids", v="uuids", nk=1, nv=1, nq=1),
    "niah_multivalue": dict(kind="niah", haystack="essay", k="words", v="numbers", nk=1, nv=4, nq=1),
    "niah_multiquery": dict(kind="niah", haystack="essay", k="words", v="numbers", nk=4, nv=1, nq=4),
    "vt":   dict(kind="variable_tracking", num_chains=1, num_hops=4),
    "cwe":  dict(kind="common_words_extraction", freq_cw=30, freq_ucw=3, num_cw=10),
    "fwe":  dict(kind="freq_words_extraction", alpha=2.0, vocab_size=2000, wordlen=6),
    "qa_1": dict(kind="qa", source="squad"),
    "qa_2": dict(kind="qa", source="hotpotqa"),
}
METRIC = {t: ("part" if c["kind"] == "qa" else "all") for t, c in TASKS.items()}


class Ctx:
    """Lazily loaded shared resources."""

    def __init__(self, tok):
        self.tok = tok
        self.prompter = Prompter(tok, "chat")
        self._hs, self._words, self._qa = None, None, {}

    @property
    def hs(self):
        if self._hs is None:
            self._hs = Haystack(self.tok, "en")
        return self._hs

    @property
    def words(self):
        if self._words is None:
            self._words = word_pool(self.hs)
        return self._words

    def qa(self, source):
        if source not in self._qa:
            import pyarrow.parquet as pq
            if source == "squad":
                rows = pq.read_table(next((RAW / "rajpurkar__squad_v2").glob("*/validation-*.parquet"))).to_pylist()
                docs = sorted({r["context"] for r in rows})
                di = {c: i for i, c in enumerate(docs)}
                by_title = {}
                for r in rows:
                    by_title.setdefault(r["title"], set()).add(di[r["context"]])
                qas = [{"query": r["question"], "outputs": list(r["answers"]["text"]), "context": [di[r["context"]]],
                        "more": sorted(by_title[r["title"]] - {di[r["context"]]})}
                       for r in rows if len(r["answers"]["text"]) > 0]
            else:
                rows = pq.read_table(next((RAW / "hotpotqa__hotpot_qa").glob("distractor/validation-*.parquet"))).to_pylist()
                para = lambda r: [f"{t}\n{''.join(s)}" for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
                docs = sorted({p for r in rows for p in para(r)})
                di = {c: i for i, c in enumerate(docs)}
                qas = [{"query": r["question"], "outputs": [r["answer"]], "context": [di[p] for p in para(r)], "more": []}
                       for r in rows]
            self._qa[source] = (qas, docs)
        return self._qa[source]


# ----------------------------------------------------------------------------- generators: (ctx, cfg, units, rng) -> request
def _rand(rng, kind, ctx):
    if kind == "numbers":
        return str(rng.randint(10 ** 6, 10 ** 7 - 1))
    if kind == "uuids":
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))
    w = ctx.words
    return f"{rng.choice(w)}-{rng.choice(w)}"


def gen_niah(ctx, c, units, rng):
    keys, values, needles = [], [], []
    for _ in range(c["nk"]):
        keys.append(_rand(rng, c["k"], ctx))
        vals = []
        for _ in range(c["nv"]):
            vals.append(_rand(rng, c["v"], ctx))
            needles.append(NEEDLE.format(type_needle_v=c["v"], key=keys[-1], value=vals[-1]))
        values.append(vals)
    rng.shuffle(needles)
    if c["haystack"] == "essay":
        sents = ctx.hs.span(units, rng)
        pos = [0] + sorted(int(len(sents) * d / 100) for d in rng.sample(DEPTHS, len(needles))) + [len(sents)]
        parts = []
        for i in range(1, len(pos)):
            parts.append(" ".join(sents[pos[i - 1]:pos[i]]))
            if i - 1 < len(needles):
                parts.append(needles[i - 1])
        context = " ".join(p for p in parts if p)
    else:
        if c["haystack"] == "noise":
            sents = [NOISE] * units
        else:
            sents = [NEEDLE.format(type_needle_v=c["v"], key=_rand(rng, c["k"], ctx), value=_rand(rng, c["v"], ctx))
                     for _ in range(units)]
        for idx, nd in zip(sorted(rng.sample(range(units), len(needles)), reverse=True), needles):
            sents.insert(idx, nd)
        context = "\n".join(sents)
    q_idx = rng.sample(range(c["nk"]), c["nq"])
    queries = [keys[i] for i in q_idx]
    answers = [a for i in q_idx for a in values[i]]
    query = ", ".join(queries[:-1]) + ", and " + queries[-1] if len(queries) > 1 else queries[0]
    tmpl, pre, tv = TEMPLATES["niah"]["template"], TEMPLATES["niah"]["answer_prefix"], c["v"]
    if c["nq"] * c["nv"] == 1:     # RULER's singular rewrite (applied to template + answer prefix)
        fix = lambda s: s.replace("Some", "A").replace("are all", "is").replace("are", "is").replace("answers", "answer")
        tmpl, pre, tv = fix(tmpl), fix(pre), tv[:-1]
    return {"user": tmpl.format(type_needle_v=tv, context=context, query=query),
            "answer_prefix": pre.format(type_needle_v=tv, query=query), "gold": answers}


def _vt_chain(rng, hops, k):
    names = set()
    while len(names) < hops + 1:
        names.add("".join(rng.choices(string.ascii_uppercase, k=k)))
    names = rng.sample(sorted(names), hops + 1)
    chain = [f"VAR {names[0]} = {rng.randint(10000, 99999)}"] + [f"VAR {names[j + 1]} = VAR {names[j]} " for j in range(hops)]
    return names, chain


def _vt_text(rng, n_noise, hops, k):
    names, chain = _vt_chain(rng, hops, k)
    sents = [NOISE + "\n"] * n_noise
    if len(sents) <= len(chain):
        sents = [x + "." if x.strip() else x for s in sents for x in s.split(".")]
    for j, p in enumerate(sorted(rng.sample(range(len(sents)), len(chain)))):
        sents.insert(p + j, chain[j])
    context = " ".join(sents).replace(". \n", ".\n")
    value = chain[0].split("=")[-1].strip()
    return context, value, names


def gen_vt(ctx, c, units, rng):
    T = TEMPLATES["variable_tracking"]
    ex_ctx, ex_val, ex_names = _vt_text(rng, 5, min(10, c["num_hops"]), 3)
    icl = (T["template"].format(context=ex_ctx, query=ex_val) +
           T["answer_prefix"].format(num_v=c["num_hops"] + 1, query=ex_val) + " ".join(ex_names))
    context, value, names = _vt_text(rng, units, c["num_hops"], 5)
    return {"user": icl + "\n\n" + T["template"].format(context=context, query=value),
            "answer_prefix": T["answer_prefix"].format(num_v=c["num_hops"] + 1, query=value), "gold": names}


def _cwe_example(rng, words, num_words, rep_c, rep_u, num_c):
    lst = rng.sample(words, num_words)
    common, uncommon = lst[:num_c], lst[num_c:]
    wl = common * rep_c + uncommon * rep_u
    rng.shuffle(wl)
    return " ".join(f"{i + 1}. {w}" for i, w in enumerate(wl)), common


def gen_cwe(ctx, c, units, rng):
    T = TEMPLATES["common_words_extraction"]
    if units > len(ctx.words):
        raise ValueError(f"cwe needs {units} distinct words, pool has {len(ctx.words)}")
    ex_ctx, ex_ans = _cwe_example(rng, ctx.words, 40, 10, 3, c["num_cw"])
    shot = (T["template"].format(context=ex_ctx) + T["answer_prefix"] + " " +
            " ".join(f"{i + 1}. {w}" for i, w in enumerate(ex_ans)))
    context, ans = _cwe_example(rng, ctx.words, max(units, c["num_cw"] + 1), c["freq_cw"], c["freq_ucw"], c["num_cw"])
    return {"user": shot + "\n" + T["template"].format(context=context), "answer_prefix": T["answer_prefix"], "gold": ans}


def gen_fwe(ctx, c, units, rng):
    T = TEMPLATES["freq_words_extraction"]
    vocab = set()
    while len(vocab) < c["vocab_size"]:
        vocab.add("".join(rng.choices(string.ascii_lowercase, k=c["wordlen"])))
    vocab = sorted(vocab)
    rng.shuffle(vocab)
    vocab[0] = "..."                                         # the top-ranked "word" is noise (RULER)
    zeta = math.pi ** 2 / 6 if c["alpha"] == 2.0 else sum(k ** -c["alpha"] for k in range(1, 100000))
    words = [w for k, w in enumerate(vocab, 1) for _ in range(int(units * k ** -c["alpha"] / zeta))]
    rng.shuffle(words)
    return {"user": T["template"].format(context=" ".join(words)), "answer_prefix": T["answer_prefix"], "gold": vocab[1:4]}


def gen_qa(ctx, c, units, rng, q_index=None):
    T = TEMPLATES["qa"]
    qas, docs = ctx.qa(c["source"])
    q = qas[q_index if q_index is not None else rng.randrange(len(qas))]
    cur, more = list(q["context"]), list(q["more"])
    if units < len(docs):
        if units - len(cur) > len(more):
            excl = set(cur) | set(more)
            add = []
            while len(add) < units - len(cur) - len(more):        # rejection sampling (docs >> units)
                j = rng.randrange(len(docs))
                if j not in excl:
                    excl.add(j); add.append(j)
            idx = cur + more + add
        else:
            idx = cur + rng.sample(more, max(0, units - len(cur)))
    else:
        idx = list(range(len(docs)))
    sel = [docs[i] for i in idx]
    rng.shuffle(sel)
    context = "\n\n".join(DOC_PROMPT.format(i=i + 1, document=d) for i, d in enumerate(sel))
    return {"user": T["template"].format(context=context, query=q["query"]), "answer_prefix": T["answer_prefix"],
            "gold": q["outputs"]}


GEN = {"niah": gen_niah, "variable_tracking": gen_vt, "common_words_extraction": gen_cwe,
       "freq_words_extraction": gen_fwe, "qa": gen_qa}


def _u0(c, L):
    k = c["kind"]
    if k == "niah":
        return {"noise": L // 26, "essay": int(L * 0.9), "needle": L // (60 if c["k"] == "uuids" else 24)}[c["haystack"]]
    return {"variable_tracking": L // 26, "common_words_extraction": L // 16, "freq_words_extraction": L // 3,
            "qa": max(2, L // 180)}[k]


# ----------------------------------------------------------------------------- building with the length rule
def measure(ctx, req):
    """Tokens the request occupies: rendered prompt (chat layout; base is never longer) + max_new + 2."""
    return len(ctx.prompter.render(req)) + req["max_new"] + 2


def _make(ctx, task, L, i, seed, units):
    c = TASKS[task]
    rng = seeded("ruler", task, L, i, seed)
    r = GEN[c["kind"]](ctx, c, units, rng)
    r.update(id=f"ruler/{task}/{L}/{i}", bench="ruler", task=task, length=L, max_new=TEMPLATES[c["kind"]]["max_new"],
             metric=METRIC[task], units=units)
    return r


def search_units(ctx, task, L, seed, u_min=1):
    """Largest haystack size (in the task's units) whose sample-0 request fits L (secant search, then step down)."""
    u = max(u_min, _u0(TASKS[task], L))
    m = measure(ctx, _make(ctx, task, L, 0, seed, u))
    hist, slope = [(u, m)], None
    for _ in range(12):
        if len(hist) >= 2 and hist[-1][0] != hist[-2][0]:
            s = (hist[-1][1] - hist[-2][1]) / (hist[-1][0] - hist[-2][0])
            slope = s if s > 0 else slope
        if slope is None:
            slope = max(1e-3, m / max(u, 1))
        nu = max(u_min, u + int((L - m) / slope * (0.997 if m < L else 1.0)))
        if nu == u:
            break
        u, m = nu, measure(ctx, _make(ctx, task, L, 0, seed, nu))
        hist.append((u, m))
        if m <= L and L - m <= max(2 * slope, 0.003 * L):
            break
    # a secant over a small step is noisy (one sentence more or less): keep the slope near the average tokens per unit
    avg = max(1e-3, m / max(u, 1))
    slope = min(max(slope, 0.6 * avg), 1.5 * avg)
    while m > L and u > u_min:
        u = max(u_min, u - max(1, int((m - L) / slope) + 1))
        m = measure(ctx, _make(ctx, task, L, 0, seed, u))
    return u, slope



def fit_sample(make, meas, L, u0, slope, grow, max_iter=40):
    """Per-sample size search inside a bracket: lo = largest size known to fit, hi = smallest known not to fit.
    The secant step is used when it lands strictly inside the bracket, otherwise bisection (a per-sample slope far from
    the task average -- e.g. a SQuAD article with very long paragraphs -- cannot make it oscillate). Shrink-only tasks
    stop at the first fit; grow tasks stop within 2 units of L. Returns (tokens, request) or None."""
    lo, hi, u = None, None, u0
    for _ in range(max_iter):
        r = make(u)
        m = meas(r)
        if m <= L:
            if lo is None or u > lo[0]:
                lo = (u, m, r)
            if not grow or L - m <= 2 * slope:
                break
            est = u + max(1, int((L - m) / slope))
        else:
            hi = u if hi is None else min(hi, u)
            est = u - max(1, int((m - L) / slope) + 1)
        a = lo[0] if lo else 0
        if hi is not None and hi - a <= 1:
            break
        if not (est > a and (hi is None or est < hi)):
            est = (a + hi) // 2 if hi is not None else a + 1
        u = max(1, est)
    return (lo[1], lo[2]) if lo else None


def build(tok, L, n, seed=0, tasks=None, ctx=None, log=print):
    """n requests per task at length L (deterministic in (task, L, i, seed); sample i is the same for any n)."""
    ctx = ctx or Ctx(tok)
    out = []
    for task in tasks or list(TASKS):
        u, slope = search_units(ctx, task, L, seed)
        fills = []
        grow = TASKS[task]["kind"] == "qa"          # QA documents vary a lot in length: also grow under-filled samples
        for i in range(n):
            best = fit_sample(lambda ui: _make(ctx, task, L, i, seed, ui), lambda r: measure(ctx, r), L, u, slope, grow)
            if best is None:
                raise ValueError(f"{task} sample {i} cannot fit {L}")
            m, r = best
            r["n_tok"] = m
            fills.append(m / L)
            out.append(r)
        log(f"[ruler] {task} L={L} units={u} n={n} fill min/mean {min(fills):.3f}/{mean(fills):.3f}")
    return out


# ----------------------------------------------------------------------------- scoring (RULER evaluate.py)
def postprocess(pred):
    import re
    return re.sub(r"[\x00-\x1f]", "\n", pred.strip()).strip()


def score_one(pred, gold, metric):
    p = postprocess(pred).lower()
    hits = [1.0 if g.lower() in p else 0.0 for g in gold]
    return sum(hits) / len(hits) if metric == "all" else max(hits)


def aggregate(reqs, scores):
    by = {}
    for r, s in zip(reqs, scores):
        by.setdefault(r["task"], []).append(s)
    per_task = {t: round(100 * mean(v), 2) for t, v in by.items()}
    return {"score": round(mean(per_task.values()), 2), "per_task": per_task, "n_per_task": {t: len(v) for t, v in by.items()}}
