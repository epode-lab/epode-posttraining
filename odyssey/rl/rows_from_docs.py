#!/usr/bin/env python3
"""rows_from_docs.py OUT_DIR N_ROWS SEED FILE:SHARE [FILE:SHARE ...] (H200, 2026-12-16): pack plain-text documents into training
rows for the trainer's row hook (same format as /opt/fd1t/fmt_v4_1/rows.u16: one uint16 token stream, documents separated by
token 0, cut into rows of 4097 tokens). FILE is a .jsonl with a "text" field; SHARE is the fraction of tokens taken from it.
Documents are drawn in a seeded random order without repetition and the sources are interleaved; markdown image links are removed.
Writes rows.u16 and DATA_CARD.json (documents and tokens per source)."""
import json, os, random, re, sys, numpy as np
from tokenizers import Tokenizer
OUT, NR, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); specs = [a.rsplit(":", 1) for a in sys.argv[4:]]; os.makedirs(OUT, exist_ok=True)
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); W = 4097; need = NR * W; rng = random.Random(SEED); IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)\s*")
docs = []; card = dict(rows=NR, row_tokens=W, seed=SEED, sources={})
for f, sh in specs:
    texts = [IMG.sub("", json.loads(l)["text"]) for l in open(f, encoding="utf-8")]; rng.shuffle(texts); goal = float(sh) * need; got = 0; n = 0
    for i in range(0, len(texts), 500):
        for t, e in zip(texts[i:i + 500], tok.encode_batch(texts[i:i + 500], add_special_tokens=False)):
            if not e.ids or min(e.ids) < 32 or len(e.ids) > 3800: continue
            docs.append([0] + e.ids); got += len(e.ids) + 1; n += 1
            if got >= goal: break
        if got >= goal: break
    card["sources"][os.path.basename(f)] = dict(docs=n, tokens=got, share_asked=float(sh), available_docs=len(texts), exhausted=got < goal)
rng.shuffle(docs); stream = [x for d in docs for x in d]
while len(stream) < need: stream += stream[:need - len(stream)]           # only if the sources ran short (recorded as exhausted)
np.asarray(stream[:need], dtype=np.uint16).reshape(NR, W).tofile(OUT + "/rows.u16"); card["docs"] = len(docs)
json.dump(card, open(OUT + "/DATA_CARD.json", "w"), indent=1); print("ROWS_DONE", json.dumps(card), flush=True)
