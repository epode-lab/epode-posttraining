#!/usr/bin/env python3
"""Shared pieces of the Saga long-context data pipeline (saga_longctx).

* tok17 encoding of plain text: literal control strings (<|eot|>, <|user|>, ... ids 0-31) are stripped first, because tok17
  encodes them to control ids even with add_special_tokens=False (flagship pitfall); every output id is checked to be >= 32.
* docstore: what every source converter writes. Per worker tag:
    <dir>/<tag>.u16        tok17 ids of all documents, concatenated, no EOT
    <dir>/<tag>.idx.npy    int64 offsets, n_docs + 1
    <dir>/<tag>.meta.jsonl one line per document (n_tok, origin, lang, decon action, ...)
    <dir>/<tag>.DONE       json stats; written last (atomic rename), readers only use tags with DONE
* 13-gram decontamination (word unit, hashing, CJK and short-run rules copied from the flagship
  pretrain_next/data1t_v2/code/pipeline/decontam.py so the grams are identical to /opt/fd1t/decon/master_index13.npz).
  Index classes: 0 = short benchmark items (ev2 frozen requests + the flagship master index), 1 = long-context benchmark texts
  (contexts / questions / answers dumped by longx). Policy (check_text):
    - document < SHORT_DOC_WORDS words: any class-0 hit or >= LONG_DROP class-1 grams -> drop (classic "when in doubt, drop");
    - longer documents (books, repos, papers): >= LONG_DROP distinct class-1 grams -> drop (it IS a benchmark context);
      otherwise every paragraph that holds a matched 13-gram is cut out (a quoted sentence must not cost a whole book).
"""
import json, os, re, unicodedata
import numpy as np

TOK17 = os.environ.get('LC_TOK17', '/opt/fd1t/tok/bpe65536_r1.json')
EOT = 0
N = 13
SHORT_DOC_WORDS = 2000
LONG_DROP = 50
WORD = re.compile(r'[㐀-鿿豈-﫿]|[^\W_]+', re.UNICODE)
AR_DIAC = re.compile('[ؐ-ًؚ-ٰٟۖ-ۭـ]')
POW = np.array([pow(0x9E3779B97F4A7C15, i, 1 << 64) for i in range(N)], dtype=np.uint64)
CTRL = re.compile(r'<\|(?:eot|image|audio|video|user|assistant|system|think|/think|reserved_\d+)\|>')


# ----------------------------------------------------------------------------- tok17
class Tok17:
    def __init__(self, path=TOK17):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(path)

    def encode(self, text):
        text = CTRL.sub('', text)
        ids = np.asarray(self.tok.encode(text, add_special_tokens=False).ids, dtype=np.int64)
        if len(ids) and ids.min() < 32:               # should never happen after CTRL stripping; never let a control id through
            ids = ids[ids >= 32]
        return ids.astype(np.uint16)

    def encode_batch(self, texts):
        out = self.tok.encode_batch([CTRL.sub('', t) for t in texts], add_special_tokens=False)
        res = []
        for e in out:
            ids = np.asarray(e.ids, dtype=np.int64)
            if len(ids) and ids.min() < 32:
                ids = ids[ids >= 32]
            res.append(ids.astype(np.uint16))
        return res

    def decode(self, ids):
        return self.tok.decode([int(x) for x in ids], skip_special_tokens=False)


def clean_text(t):
    """Light normalisation shared by every source: drop U+FFFD runs at the edges (decode of a cut multi-byte char), NULs,
    CR, and strip trailing whitespace per line. Content is otherwise untouched."""
    t = t.replace('\x00', '').replace('\r\n', '\n').replace('\r', '\n')
    t = t.strip('�').strip()
    return t


# ----------------------------------------------------------------------------- docstore
class DocWriter:
    def __init__(self, d, tag):
        os.makedirs(d, exist_ok=True)
        self.d, self.tag = d, tag
        self.f = open(f'{d}/{tag}.u16.tmp', 'wb'); self.m = open(f'{d}/{tag}.meta.jsonl.tmp', 'w')
        self.offs = [0]; self.stats = dict(docs=0, tokens=0)

    def add(self, ids, meta):
        ids = np.asarray(ids, dtype=np.uint16)
        self.f.write(ids.tobytes()); self.offs.append(self.offs[-1] + len(ids))
        meta = dict(meta, n_tok=int(len(ids))); self.m.write(json.dumps(meta, ensure_ascii=False) + '\n')
        self.stats['docs'] += 1; self.stats['tokens'] += int(len(ids))

    def close(self, extra=None):
        self.f.close(); self.m.close()
        np.save(f'{self.d}/{self.tag}.idx.npy', np.asarray(self.offs, dtype=np.int64))
        os.replace(f'{self.d}/{self.tag}.u16.tmp', f'{self.d}/{self.tag}.u16')
        os.replace(f'{self.d}/{self.tag}.meta.jsonl.tmp', f'{self.d}/{self.tag}.meta.jsonl')
        json.dump(dict(self.stats, **(extra or {})), open(f'{self.d}/{self.tag}.DONE.tmp', 'w'), ensure_ascii=False)
        os.replace(f'{self.d}/{self.tag}.DONE.tmp', f'{self.d}/{self.tag}.DONE')


def done(d, tag):
    return os.path.exists(f'{d}/{tag}.DONE')


def read_store(d):
    """Yield (tag, tokens memmap, offsets, metas) for every finished tag in a docstore dir."""
    import glob
    for p in sorted(glob.glob(f'{d}/*.DONE')):
        tag = os.path.basename(p)[:-5]
        offs = np.load(f'{d}/{tag}.idx.npy')
        toks = np.memmap(f'{d}/{tag}.u16', dtype=np.uint16, mode='r') if offs[-1] else np.zeros(0, np.uint16)
        metas = [json.loads(l) for l in open(f'{d}/{tag}.meta.jsonl')]
        yield tag, toks, offs, metas


# ----------------------------------------------------------------------------- 13-gram decontamination
def words(text):
    t = AR_DIAC.sub('', unicodedata.normalize('NFKC', text).lower())
    return WORD.findall(t)


def grams_of_words(w, cache):
    if len(w) < N:
        return np.empty(0, np.uint64)
    import xxhash
    ids = np.empty(len(w), np.uint64)
    for i, x in enumerate(w):
        v = cache.get(x)
        if v is None:
            v = xxhash.xxh64_intdigest(x.encode())
            if len(cache) < 3_000_000:
                cache[x] = v
        ids[i] = v
    n = len(ids) - N + 1; out = np.zeros(n, np.uint64)
    with np.errstate(over='ignore'):
        for j in range(N):
            out += ids[j:j + n] * POW[j]
    return out


class Decon:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.g, self.cls, self.bench, self.names = z['grams'], z['cls'], z['bench'], z['names']
        self.cache = {}

    def match(self, w):
        g = grams_of_words(w, self.cache)
        if not len(g):
            return np.zeros(0, bool), g, np.zeros(0, np.int64)
        pos = np.searchsorted(self.g, g); pos[pos >= len(self.g)] = 0
        m = self.g[pos] == g
        if m.any():                       # flagship rules: an all-CJK 13-gram needs the next one to hit too (26 chars);
            cjk = np.fromiter((len(x) == 1 and '㐀' <= x <= '鿿' for x in w), bool, len(w))     # runs of 1-2 char
            cs = np.r_[0, np.cumsum(cjk)]; win = (cs[N:] - cs[:-N]) == N                                # latin/digit words
            nxt = np.zeros(len(m), bool); nxt[:max(0, len(m) - N)] = m[N:]                             # are not evidence
            m = m & (~win | nxt)
            short = np.fromiter((len(x) <= 2 and not ('㐀' <= x[:1] <= '鿿') for x in w), bool, len(w))
            ss = np.r_[0, np.cumsum(short)]
            m = m & ((ss[N:] - ss[:-N]) < N - 2)
        return m, g, pos

    def check_text(self, text):
        """-> (action, new_text, info). action in keep / cut / drop."""
        paras = text.split('\n')
        pw = [words(p) for p in paras]
        w = [x for p in pw for x in p]
        m, g, pos = self.match(w)
        if not m.any():
            return 'keep', text, None
        cls = self.cls[pos[m]]
        n_long = int(len(np.unique(g[m][cls == 1]))); n_short = int((cls == 0).sum())
        benches = sorted(set(self.names[self.bench[pos[m]]].tolist()))[:6]
        info = dict(hits_short=n_short, hits_long=n_long, bench=benches)
        if n_long >= LONG_DROP or (len(w) < SHORT_DOC_WORDS and (n_short or n_long)):
            return 'drop', None, info
        start = np.cumsum([0] + [len(p) for p in pw])          # word index -> paragraph
        bad = set()
        for i in np.flatnonzero(m):
            a = int(np.searchsorted(start, i, side='right') - 1); b = int(np.searchsorted(start, i + N - 1, side='right') - 1)
            bad.update(range(a, b + 1))
        info['cut_paragraphs'] = len(bad)
        new = '\n'.join(p for k, p in enumerate(paras) if k not in bad)
        return 'cut', new, info
