#!/usr/bin/env python3
"""lc_render_sft.py MAX_LEN [OUT]: long-context instruction rows for the Odyssey trainer. Reads /data/pt/lcdata/data/sft/sft_<set>.jsonl
(lc_sft_convert.py: decontaminated, other models' self-identity removed), renders every conversation in the Odyssey chat layout
(data/ody_chat.py) and writes {"ids", "mask", "src", "lang"} rows with at most MAX_LEN tokens to OUT (default
/data/pt/lcdata/data/sft_rows/long_sft_le<MAX_LEN>.jsonl). Rows shorter than 3,000 tokens are left out (the short chat set covers them).
Prints counts and token totals per source."""
import collections, glob, json, os, sys
sys.path.insert(0, "/data/pt/data"); sys.path.insert(0, "/data/pt/engine")
from ody_chat import OdyRenderer
MAX = int(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else f"/data/pt/lcdata/data/sft_rows/long_sft_le{MAX}.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True); R = OdyRenderer(); st = collections.Counter(); tk = collections.Counter(); sup = collections.Counter()
with open(out + ".tmp", "w") as f:
    for p in sorted(glob.glob("/data/pt/lcdata/data/sft/sft_*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r["n_tok"] > MAX * 1.02 or r["n_tok"] < 2800: continue
            ids, mask = R.render(r["messages"])
            if not 3000 <= len(ids) <= MAX: st[r["src"] + ":skipped"] += 1; continue
            f.write(json.dumps(dict(ids=ids, mask=mask, src=r["src"], lang=r["lang"])) + "\n"); st[r["src"]] += 1; tk[r["src"]] += len(ids); sup[r["src"]] += sum(mask)
os.replace(out + ".tmp", out)
print(json.dumps(dict(out=out, rows=dict(st), tokens=dict(tk), supervised=dict(sup)), ensure_ascii=False))
