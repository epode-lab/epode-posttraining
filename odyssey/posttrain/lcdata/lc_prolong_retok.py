#!/usr/bin/env python3
"""ProLong (princeton-nlp/prolong-data-64K / -512K) -> tok17 docstore, one worker.

ProLong stores Llama-3 token ids in MDS shards: per sample `input_ids` (uint32, 65,536 or 524,288 long) and `indices`
((start, end) pairs, one per packed document). For every document: decode the Llama-3 ids to text (skip special tokens),
light clean, drop decode-broken documents (U+FFFD rate > 1e-3), 13-gram decontamination (lc_common.Decon: drop / cut
paragraphs), re-tokenize with tok17 and write it as one docstore document. Document boundaries are kept exactly
(one ProLong (start, end) span = one document); nothing is merged or split here (packing does that later).
The raw shard is downloaded into a private scratch dir and deleted after it is processed.

usage: lc_prolong_retok.py --repo princeton-nlp/prolong-data-64K --subset book-65536 --take 64 --worker 0 --nworkers 8
                           --out /data/pt/lcdata/data/docs/prolong64k [--min-tok 512]
"""
import argparse, json, os, shutil, struct, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lc_common as C

LLAMA_TOK_REPO = 'princeton-nlp/Llama-3-8B-ProLong-64k-Base'
SH_DT = [np.uint8, np.uint16, np.uint32, np.uint64]


def nd(raw, dtype):
    """mosaicml-streaming NDArray with fixed dtype, free shape: byte0 = ndim << 2 | shape-dtype code, shape, data."""
    m = raw[0]; ndim, sdt = m >> 2, SH_DT[m & 3]
    sz = np.dtype(sdt).itemsize
    shape = tuple(int(x) for x in np.frombuffer(raw, sdt, ndim, 1))
    return np.frombuffer(raw, dtype, int(np.prod(shape)), 1 + ndim * sz).reshape(shape)


def mds_samples(path, names, encs, sizes):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[:4])[0]; offs = np.frombuffer(b, np.uint32, n + 1, 4)
    nvar = sum(1 for s in sizes if s is None)
    for k in range(n):
        s = memoryview(b)[offs[k]:offs[k + 1]]
        vs = np.frombuffer(s, np.uint32, nvar, 0); pos = 4 * nvar; vi = 0; out = {}
        for name, enc, fs in zip(names, encs, sizes):
            ln = fs if fs is not None else int(vs[vi]); vi += fs is None
            raw = bytes(s[pos:pos + ln]); pos += ln
            if enc == 'str':
                out[name] = raw.decode('utf-8', 'replace')
            elif enc.startswith('ndarray:'):
                out[name] = nd(raw, np.dtype(enc.split(':')[1]))
            elif enc in ('uint64', 'int64', 'uint32', 'int32'):
                out[name] = int(np.frombuffer(raw, np.dtype(enc), 1)[0])
            else:
                out[name] = raw
        yield k, out


def shard_list(repo, subset):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type='dataset')
    return sorted(f for f in files if f.startswith(subset + '/') and f.endswith('.mds'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='princeton-nlp/prolong-data-64K'); ap.add_argument('--subset', required=True)
    ap.add_argument('--take', type=int, default=0, help='evenly spaced shards over the whole subset; 0 = all')
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--out', required=True); ap.add_argument('--min-tok', type=int, default=512)
    ap.add_argument('--decon', default='/data/pt/lcdata/data/decon/index_lc13.npz')
    ap.add_argument('--scratch', default='/data/pt/lcdata/data/raw_tmp')
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    llama = Tokenizer.from_file(hf_hub_download(LLAMA_TOK_REPO, 'tokenizer.json'))
    tok = C.Tok17(); dec = C.Decon(a.decon)
    shards = shard_list(a.repo, a.subset)
    if a.take and a.take < len(shards):
        shards = [shards[int(i * len(shards) / a.take)] for i in range(a.take)]
    mine = shards[a.worker::a.nworkers]
    outdir = f'{a.out}/{a.subset}'; os.makedirs(outdir, exist_ok=True)
    scratch = f'{a.scratch}/{a.subset}_w{a.worker}'
    print(json.dumps(dict(event='start', subset=a.subset, shards_total=len(shards), mine=len(mine))), flush=True)
    idx_cache = {}
    for sh in mine:
        tag = sh[len(a.subset) + 1:].replace('/', '_')[:-4]
        if C.done(outdir, tag):
            continue
        t0 = time.time(); procdir = os.path.dirname(sh)
        if procdir not in idx_cache:
            idx_cache[procdir] = json.load(open(hf_hub_download(a.repo, f'{procdir}/index.json', repo_type='dataset', local_dir=scratch)))
        meta = next(x for x in idx_cache[procdir]['shards'] if x['raw_data']['basename'] == os.path.basename(sh))
        names, encs, sizes = meta['column_names'], meta['column_encodings'], meta['column_sizes']
        for att in range(4):
            try:
                path = hf_hub_download(a.repo, sh, repo_type='dataset', local_dir=scratch); break
            except Exception as e:
                print(json.dumps(dict(event='download_retry', shard=sh, err=str(e)[:200])), flush=True); time.sleep(30 * (att + 1))
        else:
            print(json.dumps(dict(event='download_failed', shard=sh)), flush=True); continue
        w = C.DocWriter(outdir, tag)
        st = dict(docs_in=0, llama_tokens=0, drop_fffd=0, drop_short=0, drop_decon=0, cut_decon=0, empty=0)
        batch_t, batch_m = [], []

        def flush():
            for ids, m in zip(tok.encode_batch(batch_t), batch_m):
                if len(ids) < a.min_tok:
                    st['drop_short'] += 1; continue
                w.add(ids, m)
            batch_t.clear(); batch_m.clear()
        for k, s in mds_samples(path, names, encs, sizes):
            ids, ind = s['input_ids'], s.get('indices')
            spans = ind.reshape(-1, 2).tolist() if ind is not None and ind.size else [[0, len(ids)]]
            for j, (b0, b1) in enumerate(spans):
                st['docs_in'] += 1; st['llama_tokens'] += b1 - b0
                text = C.clean_text(llama.decode(ids[b0:b1].tolist(), skip_special_tokens=True))
                if not text:
                    st['empty'] += 1; continue
                ff = text.count('�')
                if ff > 1e-3 * len(text):
                    st['drop_fffd'] += 1; continue
                act, new, info = dec.check_text(text)
                if act == 'drop':
                    st['drop_decon'] += 1; continue
                if act == 'cut':
                    st['cut_decon'] += 1; text = new
                batch_t.append(text)
                batch_m.append(dict(src=f'{a.subset}/{tag}', sample=k, doc=j, llama_len=int(b1 - b0), domain=s.get('domain', ''),
                                    fffd=ff, decon=act if act != 'keep' else None, decon_info=info))
                if len(batch_t) >= 64:
                    flush()
        flush()
        w.close(dict(st, seconds=round(time.time() - t0, 1)))
        try:
            os.remove(path)
        except OSError:
            pass
        print(json.dumps(dict(event='shard_done', shard=sh, **st, kept=w.stats['docs'], tok17=w.stats['tokens'],
                              seconds=round(time.time() - t0, 1))), flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(dict(event='worker_done', subset=a.subset, worker=a.worker)), flush=True)


if __name__ == '__main__':
    main()
