import json, sys, statistics as st
from collections import defaultdict
sys.path.insert(0, "/opt/epode_ev2/code/ev2")
from tasks import score_ifeval_like
R = "/opt/epode_ev2/results"
reqs = [json.loads(l) for l in open("/opt/epode_ev2/requests/ifeval.jsonl")]
models = [tuple(a.split("=")) for a in sys.argv[1:]]
per = {m: defaultdict(list) for m, _ in models}
lens, toks, under = {}, {}, {}
for m, d in models:
    res = {json.loads(l)["id"]: json.loads(l) for l in open(f"{R}/{d}/ifeval.responses.jsonl")}
    L, T, U = [], [], []
    for q in reqs:
        r = res[q["id"]]; y = r["outputs"][0]
        s = score_ifeval_like(q["doc"], y)
        for iid, ok in zip(q["doc"]["instruction_id_list"], s["inst_level_strict_acc"]):
            per[m][iid].append(ok)
        L.append(len(y.split())); T.append(r["ntok"][0])
        for iid, kw in zip(q["doc"]["instruction_id_list"], q["doc"]["kwargs"]):
            if iid == "length_constraints:number_words" and kw and kw.get("relation") == "at least":
                U.append(len(y.split()) < kw["num_words"])
    lens[m], toks[m], under[m] = L, T, U
for m in per:
    print(m, "median words %d" % st.median(lens[m]), "mean tok %.0f" % st.mean(toks[m]),
          "| 'at least N words' prompts under-length: %d/%d" % (sum(under[m]), len(under[m])))
ids = sorted(per[models[0][0]], key=lambda i: -len(per[models[0][0]][i]))
rows = []
for i in ids:
    n = len(per[models[0][0]][i])
    if n < 8: continue
    v = [100 * sum(per[m][i]) / n for m, _ in models]; a, b, c = v[0], v[1], v[-1]
    rows.append((c - a, i, n, a, b, c))
rows.sort()
print("instruction (n): S4 -> R1 -> R2 pass%  [biggest drops]")
for d, i, n, a, b, c in rows[:10]:
    print(f"  {i} ({n}): {a:.0f} -> {b:.0f} -> {c:.0f}")
print("[biggest gains]")
for d, i, n, a, b, c in rows[-4:]:
    print(f"  {i} ({n}): {a:.0f} -> {b:.0f} -> {c:.0f}")
