#!/usr/bin/env python3
"""IFEval instruction-level strict accuracy split into the constraint types the IF-RL rounds reward and the five they never
reward (ifrl.HELD_OUT). usage: ifheld.py RUN [RUN ...]"""
import json, sys
sys.path.insert(0, "/opt/epode_ev2/code/ev2"); sys.path.insert(0, "/opt/epode_data2/code/data2")
from tasks import score_ifeval_like
from ifrl import HELD_OUT
reqs = [json.loads(l) for l in open("/opt/epode_ev2/requests/ifeval.jsonl")]
for run in sys.argv[1:]:
    res = {json.loads(l)["id"]: json.loads(l)["outputs"][0] for l in open(f"/opt/epode_ev2/results/{run}/ifeval.responses.jsonl")}
    acc = {"held_out": [], "rewarded": [], "never_generated": []}
    prompt = []
    for q in reqs:
        s = score_ifeval_like(q["doc"], res[q["id"]]); prompt.append(s["prompt_level_strict_acc"])
        for iid, ok in zip(q["doc"]["instruction_id_list"], s["inst_level_strict_acc"]):
            import ifgen
            grp = "held_out" if iid in HELD_OUT else ("rewarded" if iid in set(ifgen.EN_IDS) | set(ifgen.ZH_IDS) else "never_generated")
            acc[grp].append(ok)
    print("IFHELD", run, "prompt_strict %.1f" % (100 * sum(prompt) / len(prompt)),
          " ".join("%s %.1f (n=%d)" % (k, 100 * sum(v) / max(1, len(v)), len(v)) for k, v in acc.items()))
