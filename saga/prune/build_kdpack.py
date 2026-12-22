"""Distillation data for the progressive pruning of Saga Chat (2026-11-28). Packed rows in the pack_sft.py layout
(DIR/{rows.bin uint32 [N, seq+1], mask.bin uint8 [N, seq+1], meta.json}, DIR_val the same), so train_kd.py reuses
train_chat.py's loader. Two parts, shuffled together at the row level:
  text  Saga's own decontaminated pretraining shards (bpe65536_r1 u16, documents start at <|eot|> = 0), the knowledge that
        MMLU / avg8 measure: dclm13 30%, fwedu13 22%, wiki13 18%, stack_edu_top 15%, finemath13 15%; documents of
        64-8,000 tokens, every token in the loss
  chat  every row of pack_v5 (the Chat v5 SFT pack) with its own assistant-only mask, so the student also learns the
        teacher's chat behaviour
No benchmark-derived shard (b17_* / medmcqa / hellaswag) is used.
usage: build_kdpack.py OUT_DIR TEXT_TOKENS [--val-rows 96]"""
import glob, json, os, random, sys
import numpy as np
OUT, TT = sys.argv[1], int(float(sys.argv[2])); VALR = 96; SEQ = 4096; W = SEQ + 1
SRC = [('dclm13_v7', .30), ('fwedu13_v7', .22), ('wiki13_v7', .18), ('stack_edu_top_v7', .15), ('finemath13_v7', .15)]
CHAT = '/opt/saga_chat/data/pack_v5'
rng = random.Random(20261128)


def docs_of(d, need):
    files = [f for f in glob.glob(f'/opt/data26/out/{d}/**/*.u16', recursive=True) if not os.path.islink(f) and os.path.exists(f)]
    rng.shuffle(files); got = 0
    for f in files:
        a = np.fromfile(f, dtype=np.uint16)
        z = np.flatnonzero(a == 0); b = list(z) + [len(a)]
        order = list(range(len(b) - 1)); rng.shuffle(order)
        for i in order:
            seg = a[b[i]:b[i + 1]]
            if 64 <= len(seg) <= 8000:
                yield seg.astype(np.uint32); got += len(seg)
                if got >= need: return


# text: interleave the sources' documents, cut into rows of SEQ+1 (a document may run over a row boundary, as pack_sft does)
streams = [(d, docs_of(d, int(TT * s * 1.02) + VALR * W)) for d, s in SRC]
shares = np.array([s for _, s in SRC])
buf, rows, stats = [], [], {d: 0 for d, _ in SRC}
alive = [True] * len(streams); fill = 0
while any(alive):
    p = shares * np.array(alive); p = p / p.sum()
    k = int(np.random.default_rng(rng.randrange(1 << 30)).choice(len(streams), p=p))
    try: seg = next(streams[k][1])
    except StopIteration: alive[k] = False; continue
    buf.append(seg); fill += len(seg); stats[streams[k][0]] += len(seg)
    while fill >= W:
        cat = np.concatenate(buf); rows.append(cat[:W]); rest = cat[W:]; buf = [rest] if len(rest) else []; fill = len(rest)
text = np.stack(rows); rng.shuffle(text_idx := list(range(len(text)))); text = text[text_idx]
tval, text = text[:VALR], text[VALR:]
# chat: all of pack_v5 with its masks
cm = json.load(open(f'{CHAT}/meta.json')); cn = cm['rows']
crow = np.memmap(f'{CHAT}/rows.bin', dtype=np.uint32, mode='r', shape=(cn, W)); cmask = np.memmap(f'{CHAT}/mask.bin', dtype=np.uint8, mode='r', shape=(cn, W))
n = len(text) + cn; perm = np.random.default_rng(28).permutation(n)
os.makedirs(OUT, exist_ok=True)
R = np.memmap(f'{OUT}/rows.bin', dtype=np.uint32, mode='w+', shape=(n, W)); Mk = np.memmap(f'{OUT}/mask.bin', dtype=np.uint8, mode='w+', shape=(n, W))
for j, src in enumerate(perm):
    if src < len(text): R[j] = text[src]; Mk[j] = 1
    else: R[j] = crow[src - len(text)]; Mk[j] = cmask[src - len(text)]
R.flush(); Mk.flush()
meta = dict(seq=SEQ, rows=int(n), kind='saga7b', text_rows=int(len(text)), chat_rows=int(cn), text_tokens=int(len(text) * W),
            src_tokens={k: int(v) for k, v in stats.items()}, chat_pack=CHAT)
json.dump(meta, open(f'{OUT}/meta.json', 'w'), indent=1)
os.makedirs(OUT + '_val', exist_ok=True)   # text-only validation rows (the chat validation stays pack_v5_val)
tval.astype(np.uint32).tofile(f'{OUT}_val/rows.bin'); np.ones_like(tval, dtype=np.uint8).tofile(f'{OUT}_val/mask.bin')
json.dump(dict(seq=SEQ, rows=int(len(tval)), kind='saga7b'), open(f'{OUT}_val/meta.json', 'w'))
print('KDPACK', json.dumps(meta), flush=True)
