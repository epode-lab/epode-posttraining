"""build_pairs.py ONPOLICY.jsonl OUT_PAIRS.jsonl [MAX_PER_FLAG] — preference pairs from the model's own mistakes.

For every row whose greedy answer was flagged (nostop / loop / long / wrong): chosen = the teacher's reply, rejected = the model's
own answer. Rows are balanced: at most MAX_PER_FLAG pairs per first flag. Prints the counts.
"""
import json, random, sys
from collections import Counter, defaultdict


def main(inp, out, cap):
    by = defaultdict(list)
    for l in open(inp):
        r = json.loads(l); a = r["answers"][0]
        if a["ok"] or not a["text"].strip() or a["text"].strip() == r["teacher"].strip():
            continue
        by[a["flags"][0]].append(dict(id=r["id"], src=r["src"], flags=a["flags"], messages=r["messages"], chosen=r["teacher"],
                                      rejected=a["text"], rejected_stop=a["stop"]))
    rnd = random.Random(1220); pairs = []
    for f, rows in by.items():
        rnd.shuffle(rows); pairs += rows[:cap]
    rnd.shuffle(pairs)
    with open(out, "w") as g:
        for p in pairs:
            g.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps(dict(pairs=len(pairs), by_first_flag={k: min(len(v), cap) for k, v in by.items()},
                          by_src=dict(Counter(p["src"] for p in pairs)))))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4000)
