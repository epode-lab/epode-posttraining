#!/usr/bin/env python3
"""build_rft.py OUT.jsonl SAMPLES.jsonl [SAMPLES2.jsonl ...]: reward-filtered training rows from verified on-policy samples (pt_sample.py output).
Per problem: the distinct correct samples, shortest first; MAX_KEEP of them are kept (env RFT_KEEP, default 2), only 1 when every sample was
correct (an easy problem teaches little). A sample longer than RFT_MAX_TOK tokens (default 600) is skipped. Rows are rendered in the Odyssey
chat layout with src = rft_<kind>. Prints per-kind statistics (problems, solved, rows, mean tokens)."""
import collections, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from ody_chat import OdyRenderer
R = OdyRenderer(); KEEP = int(os.environ.get("RFT_KEEP", "2")); MAXT = int(os.environ.get("RFT_MAX_TOK", "600"))
st = collections.defaultdict(lambda: collections.Counter())
with open(sys.argv[1], "w") as f:
    for path in sys.argv[2:]:
        for l in open(path):
            r = json.loads(l); k = r["kind"]; sm = r["samples"]; st[k]["problems"] += 1; st[k]["samples"] += len(sm); st[k]["correct"] += sum(s["ok"] for s in sm)
            good = sorted({re.sub(r"\s+", " ", s["text"]).strip(): s for s in sm if s["ok"] and s["n_tok"] <= MAXT}.values(), key=lambda s: s["n_tok"])
            if not good: continue
            st[k]["solved"] += 1
            for s in good[:1 if len(good) == len(sm) else KEEP]:
                ids, mask = R.render([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": s["text"]}])
                f.write(json.dumps(dict(ids=ids, mask=mask, src="rft_" + k, id=r["id"])) + "\n"); st[k]["rows"] += 1; st[k]["tokens"] += len(ids); st[k]["reply_tokens"] += s["n_tok"]
print(json.dumps({k: {**dict(v), "ok_rate": round(v["correct"] / max(1, v["samples"]), 4), "solved_rate": round(v["solved"] / max(1, v["problems"]), 4), "mean_reply_tokens": round(v["reply_tokens"] / max(1, v["rows"]), 1)} for k, v in st.items()}))
