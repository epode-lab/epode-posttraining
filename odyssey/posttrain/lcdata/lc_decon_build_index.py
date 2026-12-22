#!/usr/bin/env python3
"""Build the 13-gram decontamination index of the long-context project.

class 0 (short benchmark items): every record of /opt/epode_ev2/requests/*.jsonl (all string fields of a record = one item)
          + the flagship master index /opt/fd1t/decon/master_index13.npz (read-only; already generic-filtered, 118+ sets);
class 1 (long-context benchmarks): /data/pt/lcdata/evaldata/decon_texts/*.jsonl from longx (one record = one context /
          question / answer text; contexts deduplicated by hash).
Grams that occur in >= --generic distinct items of a class are boilerplate (Gutenberg licence header, "which of the
following") and are left out. A gram present in both classes keeps class 0 (stricter).
usage: lc_decon_build_index.py --out /data/pt/lcdata/data/decon/index_lc13.npz [--procs 8]
"""
import argparse, glob, json, os, sys, time
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lc_common as C


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def file_grams(args):
    path, kind = args
    cache = {}; G = []; I = []; n = 0
    for line in open(path, errors='replace'):
        try:
            r = json.loads(line)
        except Exception:
            continue
        text = r.get('text', '') if kind == 'long' else '\n'.join(strings(r))
        if len(text) < 40:
            continue
        g = np.unique(C.grams_of_words(C.words(text), cache))
        if len(g):
            G.append(g); I.append(np.full(len(g), n, np.int64)); n += 1
    if not G:
        return path, kind, np.empty(0, np.uint64), np.empty(0, np.int64), 0
    return path, kind, np.concatenate(G), np.concatenate(I), n


def generic_filter(G, I, thr):
    order = np.lexsort((I, G)); G, I = G[order], I[order]
    start = np.flatnonzero(np.r_[True, G[1:] != G[:-1]])
    n_items = np.diff(np.r_[start, len(G)])
    keep = n_items < thr
    return G[start][keep], int((~keep).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--generic', type=int, default=25)
    ap.add_argument('--ev2', default='/opt/epode_ev2/requests'); ap.add_argument('--long', default='/data/pt/lcdata/evaldata/decon_texts')
    ap.add_argument('--master', default='/opt/fd1t/decon/master_index13.npz')
    a = ap.parse_args(); t0 = time.time()
    jobs = [(p, 'short') for p in sorted(glob.glob(f'{a.ev2}/*.jsonl'))] + [(p, 'long') for p in sorted(glob.glob(f'{a.long}/*.jsonl'))]
    names, parts, meta = [], [], dict(files={}, generic_dropped={})
    with mp.Pool(a.procs) as pool:
        res = pool.map(file_grams, jobs, chunksize=1)
    for kind, cls in (('short', 0), ('long', 1)):
        Gs, Is, Bs = [], [], []; off = 0
        for path, k, G, I, n in res:
            if k != kind:
                continue
            name = ('ev2:' if kind == 'short' else 'long:') + os.path.basename(path)[:-6]
            names.append(name); bi = len(names) - 1
            Gs.append(G); Is.append(I + off); off += n; Bs.append((G, bi))
            meta['files'][name] = dict(items=n, grams=int(len(np.unique(G))))
        G = np.concatenate(Gs); I = np.concatenate(Is)
        keepG, dropped = generic_filter(G, I, a.generic)
        meta['generic_dropped'][kind] = dropped
        # benchmark id per kept gram: first file that has it
        allg = np.concatenate([g for g, _ in Bs]); allb = np.concatenate([np.full(len(g), b, np.uint16) for g, b in Bs])
        o = np.argsort(allg, kind='stable'); allg, allb = allg[o], allb[o]
        p = np.searchsorted(allg, keepG)
        parts.append((keepG, np.full(len(keepG), cls, np.uint8), allb[p]))
        print(kind, 'grams', len(keepG), 'generic dropped', dropped, round(time.time() - t0), 's', flush=True)
    if a.master and os.path.exists(a.master):
        z = np.load(a.master, allow_pickle=False)
        base = len(names); mn = ['fd1t:' + str(x) for x in z['names'].tolist()]; names += mn
        parts.append((z['grams'].astype(np.uint64), np.zeros(len(z['grams']), np.uint8), (z['bench'].astype(np.int64) + base).astype(np.uint16)))
        meta['master'] = dict(path=a.master, grams=int(len(z['grams'])), sets=len(mn))
        print('master grams', len(z['grams']), flush=True)
    G = np.concatenate([p[0] for p in parts]); Cl = np.concatenate([p[1] for p in parts]); B = np.concatenate([p[2] for p in parts])
    o = np.lexsort((Cl, G)); G, Cl, B = G[o], Cl[o], B[o]          # class 0 first within equal grams
    first = np.r_[True, G[1:] != G[:-1]]
    G, Cl, B = G[first], Cl[first], B[first]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, grams=G, cls=Cl, bench=B, names=np.array(names))
    meta.update(total=int(len(G)), class0=int((Cl == 0).sum()), class1=int((Cl == 1).sum()), names=len(names), seconds=round(time.time() - t0))
    json.dump(meta, open(a.out[:-4] + '.meta.json', 'w'), indent=1)
    print('INDEX_DONE', json.dumps({k: meta[k] for k in ('total', 'class0', 'class1', 'names', 'seconds')}), flush=True)


if __name__ == '__main__':
    main()
