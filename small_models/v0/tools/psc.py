import json, sys, os
sys.path.insert(0, "/opt/epode_ev2/code/ev2")
import tasks as T
for d in sys.argv[1:]:
    out = []
    for t, k in (("gsm8k", "acc"), ("math500", "acc"), ("humanevalplus", "pass@1_plus"), ("mbppplus", "pass@1_plus")):
        p = f"/opt/epode_ev2/results/{d}/{t}.responses.jsonl"
        reqs = [json.loads(l) for l in open(f"/opt/epode_ev2/requests/{t}.jsonl")]
        if not os.path.exists(p) or sum(1 for _ in open(p)) < len(reqs): out.append(f"{t} -"); continue
        res, _ = T.score(t, reqs, [json.loads(l) for l in open(p)]); out.append(f"{t} {100 * res[k]:.1f}")
    print("C", d, " | ".join(out))
