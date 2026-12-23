import json, sys
sys.path.insert(0, "/opt/epode_ev2/code/ev2")
import tasks as T
R = "/opt/epode_ev2/results/" + sys.argv[1]
for t in sys.argv[2:]:
    reqs = [json.loads(l) for l in open(f"/opt/epode_ev2/requests/{t}.jsonl")]
    try:
        recs = [json.loads(l) for l in open(f"{R}/{t}.responses.jsonl")]
    except FileNotFoundError:
        continue
    if len(recs) < len(reqs):
        print(t, "partial", len(recs), "/", len(reqs)); continue
    res, _ = T.score(t, reqs, recs)
    keep = ("natural_stop", "repetition", "pass_rate", "prompt_level_strict_acc", "all_avg", "acc", "pass@1_plus")
    print(t, {k: round(v, 4) for k, v in res.items() if k in keep})
