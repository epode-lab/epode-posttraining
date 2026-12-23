"""self_rft.py IF_SAMPLES.jsonl MATH_RFT_ROWS.jsonl OPEN_SAMPLES.jsonl OUT_ROWS.jsonl [OPEN_CAP] — rejection-sampling fine-tuning
set built only from the model's OWN answers (expert iteration from the released Instruct model, 2026-12-20).

  instruction following  if_round.py sample output: per prompt, the passing answer of median length (every constraint checker
                         passes, stopped by itself, no loop). Prompts where every sample passed are thinned to one in three.
  maths                  build_rft.py output (shortest correct, stopped, non-looping sampled answer), used as is.
  open-ended             onpolicy_gen.py greedy output on training-pool prompts: the model's own answer when it has no flag
                         (stopped, no loop, not over-long), up to OPEN_CAP rows; it anchors the model's existing style.
Because every target is something the model already produces, the set sharpens what it does well and does not pull its style
towards another writer (what made the teacher-data candidates lose instruction following and stopping).
Output: text rows {"id","src","messages"} for render_rows.py."""
import json, random, sys


def main(if_s, math_rows, open_s, out, open_cap=3000):
    rnd = random.Random(1220); c = dict(if_rows=0, if_all_pass_thinned=0, if_none_pass=0, math_rows=0, open_rows=0, open_flagged=0)
    with open(out, "w") as f:
        for l in open(if_s):
            r = json.loads(l); ok = sorted([a for a in r["answers"] if a["ok"] and a["text"].strip()], key=lambda a: a["tokens"])
            if not ok:
                c["if_none_pass"] += 1; continue
            if len(ok) == len(r["answers"]) and rnd.random() > 1 / 3:
                c["if_all_pass_thinned"] += 1; continue
            f.write(json.dumps(dict(id=r["id"], src="selfrft_if", messages=[{"role": "user", "content": r["prompt"]},
                                                                             {"role": "assistant", "content": ok[len(ok) // 2]["text"]}]), ensure_ascii=False) + "\n")
            c["if_rows"] += 1
        for l in open(math_rows):
            r = json.loads(l); r["src"] = "selfrft_math"; f.write(json.dumps(r, ensure_ascii=False) + "\n"); c["math_rows"] += 1
        rows = [json.loads(l) for l in open(open_s)]
        rnd.shuffle(rows)
        for r in rows:
            a = r["answers"][0]
            if not a["ok"] or not a["text"].strip():
                c["open_flagged"] += 1; continue
            if c["open_rows"] >= open_cap:
                break
            f.write(json.dumps(dict(id=r["id"], src="selfrft_open", messages=r["messages"] + [{"role": "assistant", "content": a["text"]}]),
                               ensure_ascii=False) + "\n"); c["open_rows"] += 1
    print(json.dumps(c))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 3000)
