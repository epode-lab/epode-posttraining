#!/usr/bin/env python3
"""Haystacks for the synthetic long-context tasks (RULER, NIAH grid), counted in tok17 tokens.

* "en": English public-domain books (Project Gutenberg shard en-00000 of manu/project_gutenberg), header/footer
  boilerplate removed, hard line wraps joined, split into sentences. No Paul Graham essays (RULER's default).
* "zh": the Chinese Gutenberg shard (zh-00000), split after 。！？.
* RULER "noise": the fixed sentence block "The grass is green. ..." (RULER's own noise haystack).

The sentence pool (a few million tok17 tokens per language, books in a seeded order) is tokenized once and cached in
<evaldata>/prep/haystack_<lang>_tok17.json, so building a 128K prompt only sums cached per-sentence token counts.
A span is a contiguous run of sentences starting at a random sentence (wrapping around the pool).
Also derives the English word pool used for RULER keys / CWE words (real words from the same books, minus the most
frequent ones) because the wonderwords lists RULER uses are not installed here.
"""
import json, os, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import RAW, EVALDATA, seeded

PREP = EVALDATA / "prep"
GUT = RAW / "manu__project_gutenberg" / "data"
GUT_FILES = {"en": "en-00000-of-00052-7cda8f63c262acf8.parquet", "zh": "zh-00000-of-00001-bca42330c6f1826c.parquet"}
POOL_TOKENS = {"en": 3_000_000, "zh": 1_500_000}
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
MAX_SENT_TOK = 160      # very long "sentences" (verse, lists) are cut into word / character chunks
START_RE = re.compile(r"\*\*\* ?START OF[^\n]*\n")
END_RE = re.compile(r"\*\*\* ?END OF")


def _clean_book(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    m = START_RE.search(text[:40000])
    if m:
        text = text[m.end():]
    m = END_RE.search(text)
    if m:
        text = text[:m.start()]
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    # drop short heading-like paragraphs (chapter titles, "Produced by" credits, illustrations)
    return [p for p in paras if len(p) >= 40 and not p.lower().startswith(("produced by", "[illustration", "transcriber"))]


ZH_SENT = re.compile(r"[^。！？]*[。！？]+[」』”’]*|[^。！？]+$")
EN_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")


def _split_sents(para, lang):
    if lang == "zh":
        return [p.strip() for p in ZH_SENT.findall(para.replace(" ", "")) if p.strip()]
    return [p for p in EN_SPLIT.split(para) if p]


class Haystack:
    def __init__(self, tok, lang="en"):
        assert lang in ("en", "zh")
        self.tok, self.lang = tok, lang
        self.sep = " " if lang == "en" else ""
        PREP.mkdir(parents=True, exist_ok=True)
        cache = PREP / f"haystack_{lang}_tok17.json"
        if cache.exists():
            d = json.loads(cache.read_text())
        else:
            d = self._build()
            tmp = cache.with_suffix(".partial")
            tmp.write_text(json.dumps(d, ensure_ascii=False))
            os.replace(tmp, cache)
        self.sents, self.ntok, self.books = d["sents"], d["ntok"], d["books"]
        self.total = sum(self.ntok)

    def _build(self):
        import pyarrow.parquet as pq
        rows = pq.read_table(GUT / GUT_FILES[self.lang]).to_pylist()
        seen, books = set(), []
        for r in rows:                                   # the shard holds some books twice (two encodings)
            bid = r["id"].split("-")[0]
            if bid not in seen:
                seen.add(bid); books.append((r["id"], r["text"]))
        seeded("haystack", self.lang).shuffle(books)
        sents, ntok, used, tot = [], [], [], 0
        for bid, text in books:
            ss = [s for p in _clean_book(text) for s in _split_sents(p, self.lang)]
            if len(ss) < 50:
                continue
            # tokenized with the separator in front, so that the token count of a joined span is (nearly) additive
            ids = self.tok.enc_batch([(self.sep + s) if self.sep else s for s in ss])
            for s, x in zip(ss, ids):
                if len(x) > MAX_SENT_TOK:              # chop very long units into ~MAX_SENT_TOK token pieces
                    step = max(1, int(len(s) * MAX_SENT_TOK / len(x)))
                    if self.lang == "en":
                        w, cur = s.split(" "), []
                        for word in w:
                            cur.append(word)
                            if len(" ".join(cur)) >= step:
                                piece = " ".join(cur); sents.append(piece); ntok.append(self.tok.count(self.sep + piece)); cur = []
                        if cur:
                            piece = " ".join(cur); sents.append(piece); ntok.append(self.tok.count(self.sep + piece))
                    else:
                        for k in range(0, len(s), step):
                            piece = s[k:k + step]; sents.append(piece); ntok.append(self.tok.count(piece))
                else:
                    sents.append(s); ntok.append(len(x))
            used.append(bid); tot = sum(ntok)
            if tot >= POOL_TOKENS[self.lang]:
                break
        return {"lang": self.lang, "books": used, "sents": sents, "ntok": ntok, "tokens": tot}

    def span(self, n_tokens, rng):
        """Contiguous sentences (random start, wrapping) whose summed token count is <= n_tokens."""
        n = len(self.sents)
        i = rng.randrange(n)
        out, tot = [], 0
        while len(out) < n:
            t = self.ntok[i]
            if tot + t > n_tokens:
                break
            out.append(self.sents[i]); tot += t
            i = (i + 1) % n
        return out

    def join(self, sents):
        return self.sep.join(sents)


def word_pool(hs_en, n_skip_top=300, min_count=2):
    """Real English words (4-10 lowercase letters) from the en haystack pool, minus the most frequent ones; sorted."""
    PREP.mkdir(parents=True, exist_ok=True)
    cache = PREP / "words_en.json"
    if cache.exists():
        return json.loads(cache.read_text())
    c = Counter(w for s in hs_en.sents for w in re.findall(r"\b[a-z]{4,10}\b", s))
    top = {w for w, _ in c.most_common(n_skip_top)}
    words = sorted(w for w, k in c.items() if k >= min_count and w not in top)
    cache.write_text(json.dumps(words))
    return words
