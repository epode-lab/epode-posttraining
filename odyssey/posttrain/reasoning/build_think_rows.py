#!/usr/bin/env python3
"""build_think_rows.py OUT_DIR SAMPLES.jsonl [...]: chat training rows for both reply modes from sampled, verified answers.

Input: pool row + "samples": [{"text", "finish", "ok", "n_tok"}] (sampler/pt_sample.py), kinds math | code | if | exact | mc. Optional fields:
"src"; "prompt_train" (user text to train on when sampling used an extra instruction such as "think step by step"). Samples may be plain solutions
or think replies. For a think reply of kind "if" the sample must carry "scored": "answer" (constraints checked on the answer part), because
pt_sample.py checks the whole text; math / mc / exact / code answers are re-checked here as far as possible without running code.
Output: train.jsonl, dev.jsonl with {"id", "kind", "mode", "src", "messages"} (input of data/render_ody.py) and MANIFEST.json. Same input and options
-> same bytes, whatever the order of the files.

Selection
 1. Samples of the same problem (kind + normalised prompt) are pooled over all files; conflicting gold answers drop the problem.
 2. Only ok, finished samples. Hard rejects: loops, a repeated line (> 30 characters) or a sentence seen three times, a result that contradicts the
    final answer or never occurs in the reasoning (maths), length limits, invalid format.
 3. quality() ranks what is left. Per problem, reasoning longer than --max-stretch x the shortest complete one + 60 tokens is dropped (long
    traces made the 12-18 model overthink), then near-duplicates (5-gram Jaccard > 0.8).
 4. Think rows by difficulty = share of correct samples in direct mode (think samples only if there are no direct ones): share <= --hard: up to
    --max-think rows; share >= --easy: one row for a fraction --easy-think of the problems; otherwise one row.
 5. One direct row per problem with share >= --min-direct (below it an answer without working would teach guessing). --direct-style answer: the
    final answer only; solution: the best plain solution as sampled. Kind "if" is always the reply as sampled.
 6. Per kind that has both modes, the larger mode is thinned to --think-share. 7. --multi-turn of the rows get one earlier turn (another problem's
    direct row), so the per-turn switch is also seen in second turns."""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, re, sys
import think_format as tf
import think_eval as te

KINDS = {"math": "math", "code": "code", "if": "if", "exact": "exact", "mc": "mc", "choice": "mc", "multiple_choice": "mc"}
HEDGE = re.compile(r"\b(?:wait|hmm+|uh|actually|maybe|perhaps|i think|i guess|i'm not sure|not sure|let me (?:double[- ]check|re-?check|re-?think|try again)|on second thought)\b"
                   r"|等等|等一下|嗯|不对|也许|我不确定|让我再(?:想|检查|看)", re.I)
LETTER_ONLY = re.compile(r"letter[^.\n]{0,30} only|(?:just|only) the letter|single letter|直接回答正确选项的字母|只回答选项字母|只写字母", re.I)


def h01(*parts):
    """Deterministic uniform number in [0, 1) from strings."""
    return int(hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:13], 16) / 16 ** 13


def repetition(text):
    """'' | 'soft' (some short line twice) | 'hard' (loop, a line of > 30 characters twice, a sentence three times)."""
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 10]; c = collections.Counter(lines)
    sents = collections.Counter(x.strip() for x in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", text) if len(x.strip()) > 15)
    if tf.loops(text) or any(n > 1 and len(l) > 30 for l, n in c.items()) or any(n > 2 for n in sents.values()): return "hard"
    return "soft" if any(n > 1 for n in c.values()) else ""


def consistency(kind, thinking, answer):
    """How well the reasoning's last result supports the final answer: 1 same last result, 0.8 stated near the end, 0.5 only earlier or not
    checkable, 0 contradiction / absent (reject)."""
    if kind == "math":
        body = tf.cut_closing(thinking)                    # a bare "the answer is 5" after 2+3=6 is no support; one that computes ("... = 5") is
        if "=" not in thinking[len(body):]: thinking = body
        v = te.extract("math", answer); x = te.as_number(v)
        if x is not None:
            n = [te.as_number(s.rstrip(".")) for s in tf.NUM.findall(thinking.replace("$", ""))]; same = [y is not None and abs(abs(y) - abs(x)) <= 1e-6 * max(1, abs(x)) for y in n]
            if same and same[-1]: return 1.0
            if any(same[-4:]): return 0.8
            if any(same): return 0.5
        nv, nt = te.norm_math(v), te.norm_math(thinking)
        return 1.0 if nv in nt[-len(nv) - 20:] else 0.8 if nv in nt[-len(nv) - 200:] else 0.5 if nv in nt else 0.0
    if kind == "mc":
        x = te.extract("mc", answer); m = None
        for m in te._ANS.finditer(thinking): pass
        if m: return 1.0 if next(g for g in m.groups() if g) == x else 0.0
        return 0.8 if re.search(rf"\(?{x}\)", thinking[-200:]) else 0.5
    if kind == "exact":
        v = te.extract("exact", answer); return 0.0 if v is None else 1.0 if v.lower() in thinking[-len(v) - 200:].lower() else 0.5
    return 0.5


def quality(kind, thinking, answer, n_tok):
    """Score of one reasoning + answer pair, about -1 .. 2; None = reject.
      + consistency (0.5 .. 1)     + 0.5 x completeness: ends like a finished sentence (half), has at least two steps (half)
      - 0.12 per doubling above 64 reasoning tokens      - 0.25 a repeated short line      - 0.1 per hedging phrase, at most 0.5"""
    r = repetition(thinking); c = consistency(kind, thinking, answer)
    if r == "hard" or c == 0.0: return None
    done = bool(re.search(r"[.!?。！？)\]}$|*`\d]\s*\Z", thinking)); steps = len([s for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", thinking) if len(s.strip()) > 3]) >= 2
    return c + 0.25 * done + 0.25 * steps - 0.12 * max(0.0, math.log2(max(1, n_tok) / 64)) - 0.25 * (r == "soft") - min(0.5, 0.1 * len(HEDGE.findall(thinking)))


def convert(kind, text, zh, letter_only):
    if kind == "math": return tf.convert_math(text, zh)
    if kind == "code": return tf.convert_code(text)
    if kind == "mc":                                       # answer-first replies such as "(C) Paris" carry no reasoning but are good direct answers
        c = tf.convert_choice(text, zh, letter_only); x = te.letter_new(text)
        return c or ((None, tf._choice(x, zh, letter_only)) if x else None)
    if kind == "exact": return tf.convert_exact(text, zh)
    return None, text.strip()                              # "if": constraints hold for the whole reply, so it cannot be cut into parts


def parts_of(p, s, drop):
    """One sample -> (thinking or None, answer, is_think_reply) or None (reason counted in drop)."""
    text, kind, tagged = s["text"], p["kind"], tf.OPEN in s["text"] or tf.CLOSE in s["text"]
    if tagged:
        e = tf.validate(text, "think")
        if e: drop["think_format_" + e[0]] += 1; return None
        th, an, _ = tf.split(text)
        if kind == "if":
            if s.get("scored") != "answer": drop["if_think_not_scored_on_answer"] += 1; return None
            return th, an, True
        if kind == "code" and tf.longest_block(an) != tf.longest_block(text): drop["code_verified_outside_answer"] += 1; return None
        c = convert(kind, an, p["zh"], p["letter_only"])
        if c is None: drop["no_final_answer"] += 1; return None
        th, an = (tf.unbox(th) if kind == "math" else th), c[1]
    else:
        c = convert(kind, text, p["zh"], p["letter_only"])
        if c is None: drop["no_final_answer"] += 1; return None
        th, an = c
    if p.get("gold") is not None and kind in ("math", "mc", "exact"):
        v = te.extract(kind, an)
        bad = (None not in (te.as_number(v), te.as_number(p["gold"])) and not te.math_equal(v, p["gold"])) if kind == "math" else not te.score(kind, an, p["gold"])
        if bad: drop["answer_differs_from_gold"] += 1; return None
    return th, an, tagged


def load(paths, drop, st):
    """Problems pooled over the files: {key: problem}."""
    P = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for ln, l in enumerate(f, 1):
                if not l.strip(): continue
                try: r = json.loads(l); kind = KINDS[r["kind"]]; prompt = r["prompt"]; samples = r["samples"]; rid = str(r["id"])
                except (ValueError, KeyError, TypeError) as e: raise SystemExit(f"{path}:{ln}: not a sample row ({e!r})")
                st["input_rows"] += 1; st["input_samples"] += len(samples); key = (kind, tf.norm_space(tf.strip_switch(prompt)))
                src = r.get("src") or re.sub(r"[_-]?\d+\Z", "", rid) or "unknown"
                q = P.setdefault(key, dict(kind=kind, variants=[], samples=[], golds=set()))
                q["variants"].append((rid, src, tf.strip_switch(r.get("prompt_train") or prompt).strip())); q["samples"] += samples
                if r.get("gold") is not None: q["golds"].add(json.dumps(r["gold"], ensure_ascii=False))
    for key in list(P):
        q = P[key]; gs = [json.loads(g) for g in sorted(q["golds"])]
        if len(gs) > 1 and not all((te.math_equal if q["kind"] == "math" else te.exact_equal)(str(gs[0]), str(g)) for g in gs[1:]): drop["problem_conflicting_gold"] += 1; del P[key]; continue
        q["id"], q["src"], q["prompt"] = min(q["variants"]); q["samples"].sort(key=lambda s: (s["text"], not s["ok"])); q["gold"] = gs[0] if gs else None; q["key"] = "\x1f".join(key)
        q["zh"] = tf.is_zh(q["prompt"]); q["letter_only"] = bool(LETTER_ONLY.search(q["prompt"]))
        if len(q["variants"]) > 1: st["merged_duplicate_problems"] += len(q["variants"]) - 1
    return P


def select(p, cfg, drop):
    """-> (think rows, direct answer or None, share of correct samples, bucket) for one problem."""
    S = p["samples"]; plain = [s for s in S if tf.OPEN not in s["text"]]; base = plain or S
    share = sum(bool(s["ok"]) for s in base) / len(base) if base else 0.0
    bucket = "unsolved" if not any(s["ok"] for s in S) else "easy" if share >= cfg.easy else "hard" if share <= cfg.hard else "medium"
    think, direct, seen = [], [], set()
    for s in S:
        if not s["ok"]: drop["not_correct"] += 1; continue
        if not s.get("finish", True): drop["not_finished"] += 1; continue
        k = tf.norm_space(s["text"])
        if k in seen: drop["duplicate_sample"] += 1; continue
        seen.add(k); c = parts_of(p, s, drop)
        if c is None: continue
        th, an, tagged = c; n_all = s.get("n_tok") or tf.est_tokens(s["text"]); n_an = tf.est_tokens(an)
        if n_an > cfg.max_answer: drop["answer_too_long"] += 1; continue
        # direct candidate: ranked by repetition, then length, then text
        whole = p["kind"] == "if" or cfg.direct_style == "solution"; body = tf.strip(s["text"]) if whole else an; rep = repetition(body) if p["kind"] != "code" else ""
        if rep != "hard" and tf.est_tokens(body) <= cfg.max_answer and not (whole and tagged and p["kind"] != "if"): direct.append((rep == "soft", tf.est_tokens(body), body))
        if th is None: drop["no_reasoning_part"] += 1; continue
        n_th = max(1, round(n_all * len(th) / max(1, len(s["text"]))))
        if n_th < cfg.min_reasoning: drop["reasoning_too_short"] += 1; continue
        if n_th > cfg.max_reasoning: drop["reasoning_too_long"] += 1; continue
        try: reply = tf.join(th, an)
        except ValueError: drop["cannot_join"] += 1; continue
        if tf.validate(reply, "think"): drop["think_format_" + tf.validate(reply, "think")[0]] += 1; continue
        q = quality(p["kind"], th, an, n_th)
        if q is None: drop["reasoning_rejected"] += 1; continue
        think.append((-round(q, 6), n_th, reply, th))
    want = cfg.max_think if bucket == "hard" else 1
    if bucket == "easy" and h01("easy", p["key"]) >= cfg.easy_think: drop["easy_problem_think_skipped"] += len(think); want = 0
    kept = []
    if think and want:
        short = min(n for _, n, _, _ in think)
        for q, n, reply, th in sorted(think):
            if len(kept) >= want: drop["over_quota"] += 1; continue
            if n > cfg.max_stretch * short + 60: drop["much_longer_than_shortest"] += 1; continue
            g = tf.shingles(th)
            if any(len(g & o) > 0.8 * len(g | o) for _, o in kept if g or o): drop["near_duplicate"] += 1; continue
            kept.append((reply, g))
    d = min(direct)[2] if direct and (share >= cfg.min_direct or p["kind"] == "if") else None
    return [r for r, _ in kept], d, share, bucket


def build(paths, cfg):
    """-> (train rows, dev rows, manifest)"""
    drop, st = collections.Counter(), collections.Counter(); P = load(paths, drop, st); rows = []; buckets = collections.defaultdict(collections.Counter)
    for key in sorted(P):
        p = P[key]
        if tf.est_tokens(p["prompt"]) > cfg.max_prompt: drop["prompt_too_long"] += 1; continue
        think, direct, share, bucket = select(p, cfg, drop); buckets[p["kind"]][bucket] += 1
        uid = p["id"] + "_" + hashlib.sha256(p["key"].encode()).hexdigest()[:6]       # ids stay unique when two pools reuse an id
        def add(mode, tag, reply):
            msgs = tf.with_mode([{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": reply}], mode)
            rows.append(dict(id=f"{uid}_{tag}", kind=p["kind"], mode=mode, src=f"{mode}_{p['src']}", messages=msgs, _dev=h01("dev", p["key"]) < cfg.dev, _key=key))
        for i, r in enumerate(think): add("think", f"t{i}", r)
        if direct is not None: add("direct", "d0", direct)
    if cfg.think_share is not None:                        # thin the larger mode, per kind
        for kind in sorted({r["kind"] for r in rows}):
            T = [r for r in rows if r["kind"] == kind and r["mode"] == "think"]; D = [r for r in rows if r["kind"] == kind and r["mode"] == "direct"]
            if not T or not D: continue
            x = cfg.think_share; nt = min(len(T), round(len(D) * x / (1 - x))) if x < 1 else len(T); nd = min(len(D), round(len(T) * (1 - x) / x)) if x > 0 else len(D)
            cut = {r["id"] for L, n in ((T, nt), (D, nd)) for r in sorted(L, key=lambda r: (h01("ratio", r["id"]), r["id"]))[n:]}
            drop["row_dropped_for_mode_ratio"] += len(cut); rows = [r for r in rows if r["id"] not in cut]
    for dev in (False, True):                              # earlier turn: a direct row of another problem in the same split, both short enough
        pool = sorted((r for r in rows if r["mode"] == "direct" and r["_dev"] == dev), key=lambda r: r["id"]); base = {r["id"]: list(r["messages"]) for r in pool}
        for r in rows:
            if r["_dev"] != dev or len(pool) < 2 or h01("turns", r["id"]) >= cfg.multi_turn: continue
            o = pool[int(h01("partner", r["id"]) * len(pool))]
            if o["_key"] == r["_key"] or sum(tf.est_tokens(m["content"]) for m in base[o["id"]]) > cfg.max_prompt: continue
            r["messages"] = tf.with_mode(base[o["id"]] + r["messages"], r["mode"]); st["multi_turn_rows"] += 1
    rows.sort(key=lambda r: (h01("order", r["id"]), r["id"])); out = {False: [], True: []}; counts = {k: collections.Counter() for k in ("by_kind", "by_mode", "by_src", "by_kind_mode", "est_reply_tokens")}
    for r in rows:
        dev = r.pop("_dev"); r.pop("_key"); out[dev].append(r); sp = "dev" if dev else "train"
        for f in ("kind", "mode", "src"): counts["by_" + f][f"{sp}/{r[f]}"] += 1
        counts["by_kind_mode"][f"{sp}/{r['kind']}/{r['mode']}"] += 1; counts["est_reply_tokens"][f"{sp}/{r['mode']}"] += tf.est_tokens(r["messages"][-1]["content"])
    man = dict(files=[os.path.basename(p) for p in sorted(paths)], config=vars(cfg), problems=len(P), input=dict(sorted(st.items())), rows=dict(train=len(out[False]), dev=len(out[True])),
               **{k: dict(sorted(v.items())) for k, v in sorted(counts.items())}, difficulty={k: dict(sorted(v.items())) for k, v in sorted(buckets.items())}, dropped=dict(sorted(drop.items())))
    return out[False], out[True], man


def parser():
    ap = argparse.ArgumentParser(description="Build think / direct chat rows from verified samples.")
    ap.add_argument("--max-think", type=int, default=2); ap.add_argument("--hard", type=float, default=0.5); ap.add_argument("--easy", type=float, default=0.875)
    ap.add_argument("--easy-think", type=float, default=0.25); ap.add_argument("--min-direct", type=float, default=0.25)
    ap.add_argument("--think-share", type=lambda s: None if s == "none" else float(s), default=0.5, help="share of think rows per kind, or none to keep all rows")
    ap.add_argument("--direct-style", choices=("answer", "solution"), default="answer"); ap.add_argument("--max-stretch", type=float, default=1.6)
    ap.add_argument("--min-reasoning", type=int, default=12); ap.add_argument("--max-reasoning", type=int, default=1500); ap.add_argument("--max-answer", type=int, default=800)
    ap.add_argument("--max-prompt", type=int, default=2000); ap.add_argument("--multi-turn", type=float, default=0.1); ap.add_argument("--dev", type=float, default=0.005)
    return ap


def check(cfg):
    for k in ("hard", "easy", "easy_think", "min_direct", "multi_turn", "dev") + (("think_share",) if cfg.think_share is not None else ()):
        if not 0 <= getattr(cfg, k) <= 1: raise SystemExit(f"--{k.replace('_', '-')} must be between 0 and 1")
    if cfg.hard >= cfg.easy: raise SystemExit("--hard must be below --easy")
    return cfg


def main(argv=None):
    ap = parser(); ap.add_argument("out"); ap.add_argument("samples", nargs="+"); a = ap.parse_args(argv); out, paths = a.out, a.samples; del a.out, a.samples; check(a)
    if a.direct_style == "answer": print("note: --direct-style answer trains bare answers without working in direct mode; watch direct-mode GSM8K / MATH, or use --direct-style solution", file=sys.stderr)
    train, dev, man = build(paths, a); os.makedirs(out, exist_ok=True)
    for name, rows in (("train", train), ("dev", dev)):
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"); man[f"sha256_{name}"] = hashlib.sha256(data).hexdigest()
        with open(os.path.join(out, name + ".jsonl"), "wb") as f: f.write(data)
    with open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8") as f: json.dump(man, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: man[k] for k in ("problems", "rows", "by_kind_mode", "dropped")}, ensure_ascii=False)); return man


if __name__ == "__main__": main()
