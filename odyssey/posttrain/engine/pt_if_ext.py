#!/usr/bin/env python3
"""pt_if_ext.py: two more instruction-following benchmarks for the fast suite, scored with the checker classes of their official repositories
(fetched to /data/pt/ext, see fetch_ext.sh). Only the checker classes are used; generation and bookkeeping are ours.

IFBench  (github allenai/IFBench, data/IFBench_test.jsonl): single-turn prompts with new constraint types. Scores: prompt-level strict and
         loose accuracy (loose = any of the 8 variants of the reply passes: first / last line removed, asterisks removed), as in IFEval.
Multi-IF (github facebookresearch/Multi-IF, HF facebook/Multi-IF, cc-by-nc): three-turn conversations whose constraints accumulate, 8 languages.
         A fixed sample of English and Chinese conversations is used; score = prompt-level strict accuracy per turn (all constraints of the
         turn followed), averaged over the three turns, per language. pythainlp (Thai only) is replaced by a stub.
"""
import csv, importlib.util, json, random, sys, types

IFBENCH = "/data/pt/ext/IFBench"; MULTIIF = "/data/pt/ext/Multi-IF"; MULTIIF_CSV = "/data/pt/ext/hf_facebook__Multi-IF/multiIF_20241018.csv"


def variants(resp):
    r = resp.split("\n"); a = ["\n".join(r[1:]).strip(), "\n".join(r[:-1]).strip(), "\n".join(r[1:-1]).strip()]
    base = [resp] + a
    return base + [x.replace("*", "") for x in base]


def follows(registry, ids, kwargs, prompt, resp):
    """True if `resp` follows every instruction (kwargs without their None values; the prompt is passed to instructions that take it)."""
    for iid, kw in zip(ids, kwargs):
        inst = registry[iid](iid); kw = {k: v for k, v in (kw or {}).items() if v is not None}
        try:
            inst.build_description(**kw); a = inst.get_instruction_args()
            if a and "prompt" in a: inst.build_description(prompt=prompt)
            if not (resp.strip() and inst.check_following(resp)): return False
        except Exception: return False
    return True


class IFBench:
    def __init__(s):
        sys.path.insert(0, IFBENCH)
        from ifbench import instructions_registry as IR
        s.reg = IR.INSTRUCTION_DICT; s.rows = [json.loads(l) for l in open(f"{IFBENCH}/data/IFBench_test.jsonl") if l.strip()]
    def prompts(s): return [r["prompt"] for r in s.rows]
    def score(s, replies):
        st = [follows(s.reg, r["instruction_id_list"], r["kwargs"], r["prompt"], t) for r, t in zip(s.rows, replies)]
        lo = [any(follows(s.reg, r["instruction_id_list"], r["kwargs"], r["prompt"], v) for v in variants(t)) for r, t in zip(s.rows, replies)]
        return dict(ifbench_strict=round(100 * sum(st) / len(st), 2), ifbench_loose=round(100 * sum(lo) / len(lo), 2)), lo


class MultiIF:
    def __init__(s, n_en=150, n_zh=150, seed=20261222):
        if "pythainlp" not in sys.modules:                     # Thai tokenizer: not needed for English / Chinese
            m = types.ModuleType("pythainlp"); t = types.ModuleType("pythainlp.tokenize"); t.sent_tokenize = t.word_tokenize = lambda x, *a, **k: [x]; m.tokenize = t
            sys.modules["pythainlp"] = m; sys.modules["pythainlp.tokenize"] = t
        spec = importlib.util.spec_from_file_location("mif_ifeval", f"{MULTIIF}/ifeval.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M); s.reg = M.INSTRUCTION_DICT
        csv.field_size_limit(10 ** 9); R = list(csv.DictReader(open(MULTIIF_CSV, encoding="utf-8"))); rnd = random.Random(seed); s.rows = []
        for lang, n in (("English", n_en), ("Chinese", n_zh)):
            pool = [r for r in R if r["language"] == lang and all(r.get(f"turn_{t}_prompt") for t in (1, 2, 3))]
            for r in rnd.sample(pool, min(n, len(pool))):
                turns = []
                for t in (1, 2, 3):
                    kws = [json.loads(k) if isinstance(k, str) else k for k in json.loads(r[f"turn_{t}_kwargs"])]
                    turns.append(dict(user=json.loads(r[f"turn_{t}_prompt"])["content"], ids=json.loads(r[f"turn_{t}_instruction_id_list"]), kwargs=kws))
                s.rows.append(dict(lang="en" if lang == "English" else "zh", turns=turns))
    def run(s, gen):
        """gen(list of message lists) -> list of reply texts. Returns (metrics, per-conversation records)."""
        hist = [[] for _ in s.rows]; ok = [[None] * 3 for _ in s.rows]; reps = [[] for _ in s.rows]
        for t in range(3):
            for h, r in zip(hist, s.rows): h.append({"role": "user", "content": r["turns"][t]["user"]})
            out = gen(hist)
            for i, (h, r, o) in enumerate(zip(hist, s.rows, out)):
                tr = r["turns"][t]; ok[i][t] = follows(s.reg, tr["ids"], tr["kwargs"], tr["user"], o); h.append({"role": "assistant", "content": o if o.strip() else "."}); reps[i].append(o)
        res = {}
        for lang in ("en", "zh"):
            idx = [i for i, r in enumerate(s.rows) if r["lang"] == lang]
            if not idx: continue
            per = [100 * sum(ok[i][t] for i in idx) / len(idx) for t in range(3)]
            res[f"multi_if_{lang}"] = round(sum(per) / 3, 2); res[f"multi_if_{lang}_turns"] = [round(x, 1) for x in per]
        return res, [dict(lang=r["lang"], ok=o, replies=rp) for r, o, rp in zip(s.rows, ok, reps)]
