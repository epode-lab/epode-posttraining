#!/usr/bin/env python3
"""Text parquet sources (Project Gutenberg, FinePDFs / FinePDFs-Edu) -> tok17 docstore, one worker.

Per document: light clean; Gutenberg: cut the licence header / footer (*** START / *** END OF THE PROJECT GUTENBERG ...);
character pre-filter (--min-chars); 13-gram decontamination (lc_common.Decon); tok17; keep >= --min-tok tokens.
Meta keeps url / host for FinePDFs (multi-document grouping later). Parquet files are downloaded one at a time into a
private scratch dir and deleted after use.

usage: lc_parquet_retok.py --source finepdfs_edu_zh --repo HuggingFaceFW/finepdfs-edu --pattern data/cmn_Hani/train/
                           --take 3 --worker 0 --nworkers 3 --out /data/pt/lcdata/data/docs [--min-tok 2048]
"""
import argparse, json, os, re, shutil, sys, time
from urllib.parse import urlparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lc_common as C

PG_START = re.compile(r'\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n', re.I)
PG_END = re.compile(r'\n[^\n]*\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG', re.I)
PG_END2 = re.compile(r'\nEnd of (?:the )?Project Gutenberg', re.I)


def strip_gutenberg(t):
    m = PG_START.search(t)
    if m:
        t = t[m.end():]
    m = PG_END.search(t) or PG_END2.search(t)
    if m:
        t = t[:m.start()]
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True); ap.add_argument('--repo', required=True); ap.add_argument('--pattern', required=True)
    ap.add_argument('--take', type=int, default=0); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--out', required=True); ap.add_argument('--min-tok', type=int, default=2048); ap.add_argument('--min-chars', type=int, default=6000)
    ap.add_argument('--max-docs-per-file', type=int, default=0)
    ap.add_argument('--exclude', default='', help='comma-separated substrings of file names to leave out (e.g. the shard used as benchmark haystack)')
    ap.add_argument('--decon', default='/data/pt/lcdata/data/decon/index_lc13.npz')
    ap.add_argument('--scratch', default='/data/pt/lcdata/data/raw_tmp')
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(a.repo, repo_type='dataset') if f.startswith(a.pattern) and f.endswith('.parquet'))
    files = [f for f in files if not any(x and x in f for x in a.exclude.split(','))]
    if a.take and a.take < len(files):
        files = [files[int(i * len(files) / a.take)] for i in range(a.take)]
    mine = files[a.worker::a.nworkers]
    tok = C.Tok17(); dec = C.Decon(a.decon)
    outdir = f'{a.out}/{a.source}'; os.makedirs(outdir, exist_ok=True)
    scratch = f'{a.scratch}/{a.source}_w{a.worker}'
    print(json.dumps(dict(event='start', source=a.source, files=len(files), mine=len(mine))), flush=True)
    for fn in mine:
        tag = os.path.basename(fn)[:-8]
        if C.done(outdir, tag):
            continue
        t0 = time.time()
        for att in range(4):
            try:
                path = hf_hub_download(a.repo, fn, repo_type='dataset', local_dir=scratch); break
            except Exception as e:
                print(json.dumps(dict(event='download_retry', file=fn, err=str(e)[:200])), flush=True); time.sleep(30 * (att + 1))
        else:
            continue
        pf = pq.ParquetFile(path)
        cols = [c for c in ('text', 'id', 'url', 'language', 'token_count') if c in pf.schema.names]
        w = C.DocWriter(outdir, tag); st = dict(docs_in=0, drop_chars=0, drop_short=0, drop_decon=0, cut_decon=0, drop_fffd=0)
        bt, bm = [], []

        def flush():
            for ids, m in zip(tok.encode_batch(bt), bm):
                if len(ids) < a.min_tok:
                    st['drop_short'] += 1; continue
                w.add(ids, m)
            bt.clear(); bm.clear()
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            d = batch.to_pydict()
            for i in range(len(d['text'])):
                st['docs_in'] += 1
                if a.max_docs_per_file and st['docs_in'] > a.max_docs_per_file:
                    break
                t = d['text'][i] or ''
                if len(t) < a.min_chars:
                    st['drop_chars'] += 1; continue
                if a.source.startswith('gutenberg'):
                    t = strip_gutenberg(t)
                t = C.clean_text(t)
                if len(t) < a.min_chars:
                    st['drop_chars'] += 1; continue
                ff = t.count('�')
                if ff > 1e-3 * len(t):
                    st['drop_fffd'] += 1; continue
                act, new, info = dec.check_text(t)
                if act == 'drop':
                    st['drop_decon'] += 1; continue
                if act == 'cut':
                    st['cut_decon'] += 1; t = new
                url = (d.get('url') or [None] * len(d['text']))[i]
                bt.append(t)
                bm.append(dict(src=f'{a.source}/{tag}', id=str((d.get('id') or [None] * len(d['text']))[i]), url=url,
                               host=urlparse(url).netloc if url else None, chars=len(t), decon=act if act != 'keep' else None, decon_info=info))
                if len(bt) >= 32:
                    flush()
            if a.max_docs_per_file and st['docs_in'] > a.max_docs_per_file:
                break
        flush()
        w.close(dict(st, seconds=round(time.time() - t0, 1)))
        try:
            os.remove(path)
        except OSError:
            pass
        print(json.dumps(dict(event='file_done', file=fn, **st, kept=w.stats['docs'], tok17=w.stats['tokens'], seconds=round(time.time() - t0, 1))), flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(dict(event='worker_done', source=a.source, worker=a.worker)), flush=True)


if __name__ == '__main__':
    main()
