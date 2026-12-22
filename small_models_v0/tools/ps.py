import json, sys, os
sys.path.insert(0, "/opt/epode_ev2/code/ev2"); sys.path.insert(0, "/opt/epode_data2/code/data2")
import tasks as T
from antirep import soft_rep
K = [("chat_open", "natural_stop"), ("chat_open", "repetition"), ("mtc", "pass_rate"), ("ifeval", "prompt_level_strict_acc"), ("multiif", "all_avg")]
for d in sys.argv[1:]:
    out = []
    for t, k in K:
        p = f"/opt/epode_ev2/results/{d}/{t}.responses.jsonl"
        if not os.path.exists(p): out.append("-"); continue
        reqs = [json.loads(l) for l in open(f"/opt/epode_ev2/requests/{t}.jsonl")]; recs = [json.loads(l) for l in open(p)]
        if len(recs) < len(reqs): out.append("-"); continue
        res, _ = T.score(t, reqs, recs); out.append(str(round(res[k] * 100, 1)))
        if t == "chat_open":
            sr = sum(soft_rep(r["outputs"][0]) for r in recs) / len(recs)
            out.append("soft%.1f" % (100 * sr))
    print("R", d, " ".join(out))
