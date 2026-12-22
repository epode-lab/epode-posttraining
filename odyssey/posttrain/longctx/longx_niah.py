#!/usr/bin/env python3
"""NIAH grid: lengths x 10 depths, English and Chinese needles, heat-map-able json.

Haystack: Gutenberg books (en / zh, longx_haystack). Needle: a random key -> random 7-digit passcode (a fresh pair per
cell and repetition, so the model cannot know it); the question asks for the passcode of that key. Depths
0, 11, 22, ..., 100 % of the haystack (needle inserted at a sentence boundary). Score = the 7 digits appear in the
answer (1 / 0). Chat mode: no answer prefix; base mode: an answer prefix that the model continues.
Length rule as RULER: rendered prompt + max_new <= L.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import Prompter, seeded, mean
from longx_haystack import Haystack

DEPTHS = [round(100 * k / 9) for k in range(10)]      # 0, 11, 22, 33, 44, 56, 67, 78, 89, 100
MAX_NEW = 32
KEYS = {
    "en": ["Amsterdam", "Lisbon", "Nairobi", "Toronto", "Santiago", "Helsinki", "Osaka", "Marseille", "Cairo", "Denver",
           "Krakow", "Lima", "Auckland", "Bergen", "Valencia", "Glasgow", "Tbilisi", "Hanoi", "Quito", "Perth"],
    "zh": ["杭州", "成都", "西安", "昆明", "青岛", "厦门", "南京", "苏州", "武汉", "长沙",
           "哈尔滨", "大连", "兰州", "贵阳", "拉萨", "桂林", "洛阳", "宁波", "合肥", "福州"],
}
NEEDLES = {
    "en": {"needle": "The secret passcode for the {key} vault is {value}.",
           "instruction": "Below is a long text. Somewhere in it, a secret passcode is hidden. Read the text, then answer "
                          "the question at the end.\n\n<text>\n{context}\n</text>\n\n{question}",
           "question": "What is the secret passcode for the {key} vault? Answer with the passcode only.",
           "answer_prefix_base": " Answer: The secret passcode for the {key} vault is"},
    "zh": {"needle": "{key}保险库的秘密口令是{value}。",
           "instruction": "下面是一段很长的文字，其中藏有一个秘密口令。请读完全文，然后回答最后的问题。\n\n<text>\n{context}\n</text>\n\n{question}",
           "question": "{key}保险库的秘密口令是什么？只回答口令数字。",
           "answer_prefix_base": " 回答：{key}保险库的秘密口令是"},
}


class Ctx:
    def __init__(self, tok):
        self.tok, self.prompter, self.hs = tok, Prompter(tok, "chat"), {}

    def hay(self, lang):
        if lang not in self.hs:
            self.hs[lang] = Haystack(self.tok, lang)
        return self.hs[lang]


def _make(ctx, lang, L, depth, rep, seed, hay_tokens):
    rng = seeded("niah", lang, L, depth, rep, seed)
    N = NEEDLES[lang]
    key, value = rng.choice(KEYS[lang]), str(rng.randint(10 ** 6, 10 ** 7 - 1))
    hs = ctx.hay(lang)
    sents = hs.span(hay_tokens, rng)
    pos = int(round(len(sents) * depth / 100))
    sents = sents[:pos] + [N["needle"].format(key=key, value=value)] + sents[pos:]
    return {"id": f"niah/{lang}/{L}/d{depth}/r{rep}", "bench": "niah", "task": lang, "length": L, "depth": depth,
            "user": N["instruction"].format(context=hs.join(sents), question=N["question"].format(key=key)),
            "answer_prefix_base": N["answer_prefix_base"].format(key=key), "max_new": MAX_NEW, "gold": [value],
            "units": hay_tokens}


def measure(ctx, r):
    """Chat-layout length plus the base-mode answer prefix (so the request fits L in both modes) + max_new."""
    return len(ctx.prompter.render(r)) + len(ctx.tok.enc(r["answer_prefix_base"])) + r["max_new"] + 2


def build(tok, L, reps=2, seed=0, langs=("en", "zh"), ctx=None, log=print):
    ctx = ctx or Ctx(tok)
    out = []
    for lang in langs:
        # haystack budget: start from L minus the template, correct once on the measured length, then per cell shrink
        u = L - 200
        r = _make(ctx, lang, L, 50, 0, seed, u)
        u = u + (L - measure(ctx, r)) - 8
        fills = []
        for d in DEPTHS:
            for rep in range(reps):
                ui = u
                r = _make(ctx, lang, L, d, rep, seed, ui)
                m = measure(ctx, r)
                while m > L:
                    ui -= (m - L) + 8
                    r = _make(ctx, lang, L, d, rep, seed, ui); m = measure(ctx, r)
                r["n_tok"] = m
                fills.append(m / L)
                out.append(r)
        log(f"[niah] {lang} L={L} cells={len(DEPTHS)}x{reps} fill min/mean {min(fills):.3f}/{mean(fills):.3f}")
    return out


def score_one(pred, gold, metric=None):
    import re
    return 1.0 if gold[0] in re.sub(r"[\s,，]", "", pred) else 0.0


def aggregate(reqs, scores):
    grid, by_lang = {}, {}
    for r, s in zip(reqs, scores):
        grid.setdefault(r["task"], {}).setdefault(str(r["depth"]), []).append(s)
        by_lang.setdefault(r["task"], []).append(s)
    heat = {lang: {d: round(100 * mean(v), 1) for d, v in sorted(g.items(), key=lambda x: int(x[0]))} for lang, g in grid.items()}
    per_lang = {lang: round(100 * mean(v), 2) for lang, v in by_lang.items()}
    return {"score": round(mean(per_lang.values()), 2), "per_task": per_lang, "heatmap_depth_pct": heat,
            "depths": DEPTHS, "n_per_task": {k: len(v) for k, v in by_lang.items()}}
