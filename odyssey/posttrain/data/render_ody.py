#!/usr/bin/env python3
"""render_ody.py ROWS.jsonl OUT.jsonl [MAX_LEN]: render text rows ({"messages": [...]}) to trainer rows ({"ids","mask","src","id"}) in the Odyssey
chat layout (ody_chat.py). Rows longer than MAX_LEN tokens or without a supervised token are dropped. Prints counts per source."""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ody_chat import OdyRenderer


def main(inp, out, max_len=2048):
    R = OdyRenderer(); n = collections.Counter(); tok = collections.Counter(); sup = 0; drop = 0
    with open(out, "w") as f:
        for l in open(inp):
            r = json.loads(l); ids, mask = R.render(r["messages"])
            if len(ids) > max_len or sum(mask) == 0: drop += 1; continue
            src = r.get("src") or (r.get("id") or "x").rsplit("_", 1)[0]
            f.write(json.dumps(dict(ids=ids, mask=mask, src=src, id=r.get("id"))) + "\n"); n[src] += 1; tok[src] += len(ids); sup += sum(mask)
    print(json.dumps(dict(rendered=sum(n.values()), dropped=drop, tokens=sum(tok.values()), supervised=sup, rows_by_source=dict(n), tokens_by_source=dict(tok))))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2048)
