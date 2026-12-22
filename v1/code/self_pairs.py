"""self_pairs.py IF_SAMPLES MATH_SAMPLES OPEN_SAMPLES OUT_PAIRS — preference pairs made only of the model's OWN samples (on-policy
preference with verifiable rewards, the method the released Instruct models were trained with, continued from them).
  instruction following  prompts with both a passing and a failing answer: chosen = passing answer of median length,
                         rejected = a failing answer (a constraint missed, no stop, or a loop)
  maths                  rows with both a correct and a wrong / non-stopping answer: chosen = the shortest correct, rejected = a failing one
  open-ended             (greedy, one answer per prompt) no pairs: these anchor the SFT replay instead
Pair rows: {"id","src","messages","chosen","rejected","rejected_stop"} for dpo_train.py."""
import json, random, sys
rnd = random.Random(1221); n = dict(if_pairs=0, math_pairs=0)
with open(sys.argv[4], "w") as f:
    for l in open(sys.argv[1]):
        r = json.loads(l); ok = sorted([a for a in r["answers"] if a["ok"] and a["text"].strip()], key=lambda a: a["tokens"])
        bad = [a for a in r["answers"] if not a["ok"] and a["text"].strip()]
        if ok and bad:
            b = rnd.choice(bad)
            f.write(json.dumps(dict(id=r["id"], src="selfpair_if", messages=[{"role": "user", "content": r["prompt"]}], chosen=ok[len(ok) // 2]["text"],
                                    rejected=b["text"], rejected_stop=b["stop"]), ensure_ascii=False) + "\n"); n["if_pairs"] += 1
    for l in open(sys.argv[2]):
        r = json.loads(l); ok = sorted([a for a in r["answers"] if a["ok"] and a["text"].strip()], key=lambda a: a["tokens"])
        bad = [a for a in r["answers"] if not a["ok"] and a["text"].strip()]
        if ok and bad:
            b = rnd.choice(bad)
            f.write(json.dumps(dict(id=r["id"], src="selfpair_math", messages=r["messages"], chosen=ok[0]["text"], rejected=b["text"],
                                    rejected_stop=b["stop"]), ensure_ascii=False) + "\n"); n["math_pairs"] += 1
print(json.dumps(n))
