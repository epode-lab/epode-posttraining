"""build_rft.py ONPOLICY_SAMPLES.jsonl OUT_ROWS.jsonl — rejection-sampling fine-tuning set from the model's own sampled answers.

For every math row with at least one sampled answer that is correct, stopped, not looping and not over-long, keep the SHORTEST
such answer as the target (the model's own correct, concise solution). Rows where every sample is already correct are thinned
to one in three (little to learn); rows the model never solves are left to the teacher data. Output: text rows for render_rows.py.
"""
import json, random, sys


def main(inp, out):
    rnd = random.Random(1220); n = solved_all = never = 0
    with open(out, "w") as f:
        for l in open(inp):
            r = json.loads(l); ok = [a for a in r["answers"] if a["ok"] and a["text"].strip()]
            if not ok:
                never += 1; continue
            if len(ok) == len(r["answers"]):
                solved_all += 1
                if rnd.random() > 1 / 3:
                    continue
            best = min(ok, key=lambda a: a["tokens"])
            f.write(json.dumps(dict(id=r["id"], src="rft_" + r["src"], messages=r["messages"] + [{"role": "assistant", "content": best["text"]}]),
                               ensure_ascii=False) + "\n"); n += 1
    print(json.dumps(dict(rft_rows=n, solved_by_every_sample=solved_all, never_solved=never)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
