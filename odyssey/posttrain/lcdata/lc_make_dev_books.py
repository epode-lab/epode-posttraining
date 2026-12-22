#!/usr/bin/env python3
"""lc_make_dev_books.py: held-out long documents for the dev loss by position and for length probes. Books of the Gutenberg shards that are
used as benchmark haystacks (en-00000, zh-00000) and therefore left out of the training data: licence header and footer removed, tokenized,
written as docstores /data/pt/lcdata/data/dev_docs/gutenberg_{en,zh}_eval. English: up to 40 books of at least 140K tokens (for 128K rows)
and 40 more of at least 20K; Chinese: every book of at least 20K tokens."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lc_common as C
from lc_parquet_retok import PG_START, PG_END, PG_END2
import pyarrow.parquet as pq
RAW = "/data/pt/longctx/evaldata/raw/manu__project_gutenberg/data"; OUT = "/data/pt/lcdata/data/dev_docs"; tok = C.Tok17()


def strip(t):
    m = PG_START.search(t[:60000]); t = t[m.end():] if m else t
    m = PG_END.search(t) or PG_END2.search(t); t = t[:m.start()] if m else t
    return C.clean_text(t)


for lang, pat, caps in (("en", "en-00000-*.parquet", ((140000, 40), (20000, 40))), ("zh", "zh-00000-*.parquet", ((20000, 10**6),))):
    rows = pq.read_table(glob.glob(f"{RAW}/{pat}")[0]).to_pylist(); seen = set(); w = C.DocWriter(f"{OUT}/gutenberg_{lang}_eval", "books"); kept = [0] * len(caps)
    for r in rows:
        bid = r["id"].split("-")[0]
        if bid in seen: continue
        seen.add(bid); t = strip(r["text"])
        if len(t) < 30000: continue
        ids = tok.encode(t)
        for k, (mn, cap) in enumerate(caps):
            if len(ids) >= mn and kept[k] < cap:
                w.add(ids, dict(origin=r["id"], lang=lang)); kept[k] += 1; break
    w.close(); print(lang, "books", w.stats)
