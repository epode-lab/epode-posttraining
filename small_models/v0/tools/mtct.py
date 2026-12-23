import json, sys
sys.path.insert(0, "/opt/epode_ev2/code/ev2")
import tasks as T
reqs = [json.loads(l) for l in open("/opt/epode_ev2/requests/mtc.jsonl")]
for d in sys.argv[1:]:
    recs = [json.loads(l) for l in open(f"/opt/epode_ev2/results/{d}/mtc.responses.jsonl")]
    res, _ = T.score("mtc", reqs, recs)
    print(d.ljust(14), round(res["pass_rate"] * 100, 1), {k[5:]: round(v * 100) for k, v in res.items() if k.startswith("type_")}, "tok", round(res["mean_tokens"]))
