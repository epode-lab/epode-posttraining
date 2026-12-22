#!/usr/bin/env python3
"""NoLiMa (amodaresi/NoLiMa; licence: Adobe Research non-commercial licence, see raw/amodaresi__NoLiMa/LICENSE -- evaluation
only, never train on it): needle-in-a-haystack where the question and the needle share almost no words, so retrieval
needs a latent association (one-hop) or two (two-hop).

Protocol (following the NoLiMa repo / paper, standard set needlesets/needle_set.json): for every needle group and test,
{CHAR} = a character name drawn from the group's character_set, {1} the needle argument, {2}/{3} the one-hop / two-hop
question arguments; the needle is inserted at depth d of a haystack cut to fit L (tok17) from one of the 5 shuffled
public-domain books (haystack/rand_shuffle for L <= 32K, rand_shuffle_long above), at a sentence boundary; the prompt
is the group's task_template. Score = the character name appears in the answer (case-insensitive), i.e. NoLiMa's
"contains" accuracy. Default 5 depths (0, 25, 50, 75, 100 %); 32 tests x 2 question types x depths x 1 book per item
(books rotate), then a seeded subsample of n items per length.
"""
import json, os, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import RAW, EVALDATA, Prompter, seeded, mean

ND = RAW / "amodaresi__NoLiMa"
CACHE = EVALDATA / "prep" / "nolima_haystack_tok17.json"
MAX_NEW = 128
DEPTHS = [0, 25, 50, 75, 100]
SENT = re.compile(r"(?<=[.!?])\s+")


def _haystacks(tok):
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    out = {}
    for sub in ("rand_shuffle", "rand_shuffle_long"):
        for p in sorted((ND / "haystack" / sub).glob("*.txt")):
            text = " ".join(open(p).read().split())
            sents = [s for s in SENT.split(text) if s]
            ntok = tok.counts([" " + s for s in sents])
            out[f"{sub}/{p.name}"] = {"sents": sents, "ntok": ntok}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(".partial")
    tmp.write_text(json.dumps(out, ensure_ascii=False))
    os.replace(tmp, CACHE)
    return out


def items(needle_set="needle_set"):
    """All (group, test, question type) items with filled needle / question and the gold character set."""
    groups = json.load(open(ND / "needlesets" / f"{needle_set}.json"))
    out = []
    for g in groups:
        for tid, t in g["tests"].items():
            a = list(t["input_args"])
            for qtype, q in g["questions"].items():
                need = [int(x) for x in re.findall(r"\{(\d)\}", q + g["needle"])]
                if any(k > len(a) for k in need):          # this test has no argument for that question type
                    continue
                a3 = a + [""] * (3 - len(a))
                out.append({"gid": g["id"], "tid": tid, "qtype": qtype, "needle": g["needle"].replace("{1}", a3[0]),
                            "question": q.replace("{1}", a3[0]).replace("{2}", a3[1]).replace("{3}", a3[2]),
                            "template": g["task_template"], "system": g.get("system_prompt") or "",
                            "chars": g["character_set"]})
    return out


def _make(tok, hs, it, L, depth, book_i, seed, budget):
    rng = seeded("nolima", it["gid"], it["tid"], it["qtype"], L, depth, seed)
    char = rng.choice(it["chars"])
    sub = "rand_shuffle" if L <= 32768 else "rand_shuffle_long"
    books = sorted(k for k in hs if k.startswith(sub + "/"))
    book = hs[books[book_i % len(books)]]
    sents, tot = [], 0
    for s, n in zip(book["sents"], book["ntok"]):          # haystack = the first `budget` tokens of the book
        if tot + n > budget:
            break
        sents.append(s); tot += n
    pos = int(round(len(sents) * depth / 100))
    needle = it["needle"].replace("{CHAR}", char)
    hay = " ".join(sents[:pos] + [needle] + sents[pos:])
    user = it["template"].replace("{haystack}", hay).replace("{question}", it["question"].replace("{CHAR}", char))
    r = {"id": f"nolima/{it['gid']}/{it['tid']}/{it['qtype']}/{L}/d{depth}", "bench": "nolima",
         "task": it["qtype"], "length": L, "depth": depth, "user": user, "max_new": MAX_NEW, "gold": [char],
         "answer_prefix_base": "\nAnswer:", "book": books[book_i % len(books)]}
    if it["system"]:
        r["system"] = it["system"]
    return r


def build(tok, L, n=None, seed=0, depths=DEPTHS, needle_set="needle_set", log=print):
    hs = _haystacks(tok)
    pr = Prompter(tok, "chat")
    meas = lambda r: len(pr.render(r)) + len(tok.enc(r["answer_prefix_base"])) + r["max_new"] + 2
    its = items(needle_set)
    combos = [(k, it, d) for k, it in enumerate(its) for d in depths]
    if n is not None and n < len(combos):
        rng = seeded("nolima/sub", L, seed)
        combos = [combos[i] for i in sorted(rng.sample(range(len(combos)), n))]
    out, budget0 = [], None
    for k, it, d in combos:
        if budget0 is None:
            r = _make(tok, hs, it, L, d, k + d, seed, L - 400)
            budget0 = L - 400 + (L - meas(r)) - 8
        b = budget0
        r = _make(tok, hs, it, L, d, k + d, seed, b)
        m = meas(r)
        while m > L:
            b -= (m - L) + 8
            r = _make(tok, hs, it, L, d, k + d, seed, b); m = meas(r)
        r["n_tok"] = m
        out.append(r)
    log(f"[nolima] L={L} n={len(out)} fill mean {mean(r['n_tok'] / L for r in out):.3f}")
    return out


def score_one(pred, gold, metric=None):
    return 1.0 if gold[0].lower() in pred.lower() else 0.0


def aggregate(reqs, scores):
    by = {}
    for r, s in zip(reqs, scores):
        by.setdefault(r["task"], []).append(s)
    return {"score": round(100 * mean(scores), 2), "per_task": {t: round(100 * mean(v), 2) for t, v in by.items()},
            "n_per_task": {t: len(v) for t, v in by.items()}}
