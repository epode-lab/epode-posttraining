#!/usr/bin/env python3
"""mix_rows.py OUT.jsonl SPEC [SPEC ...]: compose a training file from rendered row files.
SPEC = FILE[:src1,src2,...][@FRACTION]  — keep only rows of the named sources (default all) and a deterministic fraction of them (by id hash).
Example: mix_rows.py hybrid.jsonl orig/train.jsonl:magpie,dolci,rewrite,summarize teacher/train.jsonl:omi2,numina,gsm8k_train,ifb,if@0.5
Prints rows / tokens / supervised tokens per source."""
import collections, hashlib, json, sys
out = sys.argv[1]; n = collections.Counter(); tok = collections.Counter(); sup = collections.Counter()
with open(out, "w") as f:
    for spec in sys.argv[2:]:
        frac = 1.0
        if "@" in spec: spec, fr = spec.rsplit("@", 1); frac = float(fr)
        path, _, srcs = spec.partition(":"); keep = set(srcs.split(",")) if srcs else None
        for l in open(path):
            i = l.rfind('"src": "'); src = l[i + 8:l.find('"', i + 8)]
            if keep is not None and src not in keep: continue
            if frac < 1.0:
                j = l.rfind('"id": "'); rid = l[j + 7:l.find('"', j + 7)]
                if int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16) / 0xffffffff >= frac: continue
            f.write(l); r = json.loads(l); n[src] += 1; tok[src] += len(r["ids"]); sup[src] += sum(r["mask"])
print(json.dumps(dict(rows=sum(n.values()), tokens=sum(tok.values()), supervised=sum(sup.values()), by_source={k: [n[k], tok[k], sup[k]] for k in sorted(n)})))
