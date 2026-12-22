#!/usr/bin/env python3
"""Per-source report of the tok17 docstores (read-only): documents, tokens, tok17 length histogram and percentiles,
decontamination actions (drop / cut counts from the DONE stats, cut paragraphs, top benchmarks), and a light quality scan
of a seeded random sample per source (decode round trip of tok17, U+FFFD, control ids, repeated-line share, top boilerplate
lines, short head / tail snippets of <= 60 characters for eyeballing).
usage: lc_docstore_report.py --out /data/pt/lcdata/data/reports/docstores.json [--sample 40]"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lc_common as C

EDGES = [0, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 1 << 40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/data/pt/lcdata/data/docs'); ap.add_argument('--out', required=True)
    ap.add_argument('--sample', type=int, default=40)
    a = ap.parse_args()
    tok = C.Tok17(); rng = np.random.default_rng(7)
    srcs = sorted({os.path.dirname(p)[len(a.root) + 1:] for p in glob.glob(f'{a.root}/**/*.DONE', recursive=True)})
    rep = {}
    for src in srcs:
        lens = []; done = collections.Counter(); bench = collections.Counter(); cutp = []; picks = []
        for tag, toks, offs, metas in C.read_store(f'{a.root}/{src}'):
            st = json.load(open(f'{a.root}/{src}/{tag}.DONE'))
            for k, v in st.items():
                if isinstance(v, (int, float)) and k not in ('seconds',):
                    done[k] += v
            ln = np.diff(offs); lens += ln.tolist()
            for m in metas:
                if m.get('decon_info'):
                    bench.update(m['decon_info'].get('bench', [])[:2]); cutp.append(m['decon_info'].get('cut_paragraphs', 0))
            k = min(3, len(metas))
            for i in rng.choice(len(metas), size=k, replace=False) if len(metas) else []:
                picks.append((toks[offs[i]:offs[i + 1]], metas[i]))
        L = np.asarray(lens, dtype=np.int64)
        h = np.histogram(L, bins=EDGES)[0].tolist() if len(L) else []
        sel = [picks[i] for i in rng.choice(len(picks), size=min(a.sample, len(picks)), replace=False)] if picks else []
        q = collections.Counter(); lines = collections.Counter(); snips = []
        for t, m in sel:
            text = tok.decode(t[:20000])
            q['ctrl_ids'] += int((np.asarray(t) < 32).sum()) if not src.startswith('chat_') else 0
            q['fffd'] += text.count('�')
            ls = [x.strip() for x in text.split('\n') if x.strip()]
            q['repeated_line_share_x1000'] += int(1000 * (1 - len(set(ls)) / max(1, len(ls))))
            lines.update(x[:60] for x in set(ls) if len(x) > 20)
            if len(snips) < 6:
                snips.append(dict(n_tok=len(t), head=text[:60].replace('\n', ' '), tail=tok.decode(t[-40:])[-60:].replace('\n', ' ')))
        n = max(1, len(sel))
        rep[src] = dict(docs=int(len(L)), tokens=int(L.sum()) if len(L) else 0,
                        p10_p50_p90_max=[int(x) for x in np.percentile(L, [10, 50, 90, 100])] if len(L) else None,
                        hist={f'<{EDGES[i + 1] if i < 8 else "inf"}': int(x) for i, x in enumerate(h)},
                        tokens_ge_16k=int(L[L >= 16384].sum()) if len(L) else 0, tokens_ge_32k=int(L[L >= 32768].sum()) if len(L) else 0,
                        build_stats=dict(done), decon_top_bench=bench.most_common(8), decon_cut_paragraphs_mean=round(float(np.mean(cutp)), 2) if cutp else 0,
                        quality_sample=dict(n=len(sel), ctrl_ids=q['ctrl_ids'], fffd=q['fffd'], repeated_line_share=round(q['repeated_line_share_x1000'] / n / 1000, 3),
                                            boilerplate_lines=[(x, c) for x, c in lines.most_common(5) if c >= max(3, n // 4)]),
                        snippets=snips)
        print(src, json.dumps({k: rep[src][k] for k in ('docs', 'tokens', 'p10_p50_p90_max', 'tokens_ge_16k')}), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('REPORT_DONE', a.out)


if __name__ == '__main__':
    main()
