"""rescore.py RESULT_JSON TASK...: re-score saved replies of eval_think.py (math tasks) with the fixed math_verify call."""
import json, sys
sys.argv, args = ["x", "/dev/null", "think"], sys.argv[1:]
_e = open("/opt/think/eval_think_fixed.py").read(); exec(_e[:_e.index("res = json.load")])
OUT = args[0]; res = json.load(open(OUT))
for task in args[1:]:
    rows = [json.loads(l) for l in open(OUT.replace(".json", f"_{task}.jsonl"))]
    MODE = "think" if "_think" in OUT else "nothink"
    oks = [score(task, answer_part(r["out"]), r["gold"]) for r in rows]
    res[task]["acc"] = round(100.0 * sum(oks) / len(oks), 2); print("RESCORE", OUT, task, res[task])
json.dump(res, open(OUT, "w"), indent=1)
