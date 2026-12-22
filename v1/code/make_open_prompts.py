"""make_open_prompts.py OUT.jsonl [ZH_POOL.jsonl] — held-out open prompts for stop / loop / length and the pairwise judge.

English: 200 AlpacaEval prompts (tatsu-lab/alpaca_eval, read from its plain json file).
Chinese: 100 single-turn prompts from a held-out pool file (normalized rows; e.g. Infinity-Instruct zh rows that were not
selected as teacher tasks), 8..300 characters. Every prompt is also written to OUT.decontam.jsonl ({"text": ...}) so it can be
added to the contamination index and kept out of training.
"""
import json, random, sys
from huggingface_hub import hf_hub_download


def main(out, zh_pool=None, exclude=None):
    skip = {json.loads(l)["id"] for l in open(exclude)} if exclude else set()
    rnd = random.Random(1220)
    p = hf_hub_download("tatsu-lab/alpaca_eval", "alpaca_eval.json", repo_type="dataset")
    en = [r["instruction"] for r in json.load(open(p))]
    rnd.shuffle(en)
    rows = [dict(lang="en", prompt=t, source="alpaca_eval") for t in en[:200]]
    if zh_pool:
        zh = []
        for line in open(zh_pool):
            r = json.loads(line)
            if r["id"] in skip:
                continue
            us = [m["content"] for m in r["messages"] if m["role"] == "user"]
            if len(us) == 1 and 8 <= len(us[0]) <= 300:
                zh.append(us[0])
        rnd.shuffle(zh)
        rows += [dict(lang="zh", prompt=t, source="zh_pool") for t in zh[:100]]
    with open(out, "w") as f, open(out.replace(".jsonl", "") + ".decontam.jsonl", "w") as g:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); g.write(json.dumps(dict(text=r["prompt"]), ensure_ascii=False) + "\n")
    print(len(rows), "prompts", sum(r["lang"] == "zh" for r in rows), "zh")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else None)
