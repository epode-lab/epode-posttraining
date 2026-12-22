#!/usr/bin/env python3
"""farm_select.py FARM_OUT_DIR SELECT_DIR [K]: turn the sampling farm's verified answers (a100_farm.sh, finished shards only) into
  * rl_signal_<kind>.jsonl  RL prompts that give a learning signal: 1 <= correct <= K-2 of the K answers (pool rows without samples,
                            plus "pass" = correct / K). Prompts the model always or never solves are left out (no GRPO signal).
  * rft_<kind>.jsonl        rejection-sampling SFT rows {"messages": [user, assistant], "src", "id"}: the shortest correct answer of every
                            prompt that is not trivial (pass <= 0.75); render with data/render_ody.py.
  * dpo_<kind>.jsonl        on-policy pairs {"id", "src", "prompt", "chosen", "rejected"}: chosen = the shortest correct answer, rejected =
                            a wrong answer that still ended by itself (so the pair teaches correctness, not length), one pair per prompt.
  * SELECT_STATS.json       counts per kind and pass-rate histogram.
"Correct" is the farm's verdict: verified, ended by itself, no loop."""
import collections, glob, json, os, sys

src_dir, out_dir = sys.argv[1], sys.argv[2]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
os.makedirs(out_dir, exist_ok=True)
stats = collections.defaultdict(lambda: collections.Counter()); hist = collections.defaultdict(lambda: [0] * (K + 1))
outs = {}


def w(name, row):
    if name not in outs: outs[name] = open(os.path.join(out_dir, name + ".tmp"), "w")
    outs[name].write(json.dumps(row, ensure_ascii=False) + "\n")


for done in sorted(glob.glob(os.path.join(src_dir, "*.done"))):
    shard = done[:-5] + ".jsonl"
    for line in open(shard):
        r = json.loads(line); sm = r.pop("samples"); kind = r["kind"]
        if len(sm) != K: stats[kind]["bad_k"] += 1; continue
        ok = [s for s in sm if s["ok"]]; n = len(ok); hist[kind][n] += 1; stats[kind]["prompts"] += 1
        if 1 <= n <= K - 2:
            w(f"rl_signal_{kind}", {**r, "pass": n / K}); stats[kind]["rl_signal"] += 1
        if n >= 1 and n / K <= 0.75:
            best = min(ok, key=lambda s: (s["n_tok"], s["text"]))
            w(f"rft_{kind}", {"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": best["text"]}], "src": f"rft_{kind}", "id": r["id"]})
            stats[kind]["rft"] += 1
        bad = [s for s in sm if not s["ok"] and s["finish"] and s["text"].strip()]
        if ok and bad:
            best = min(ok, key=lambda s: (s["n_tok"], s["text"])); rej = min(bad, key=lambda s: abs(s["n_tok"] - best["n_tok"]))
            w(f"dpo_{kind}", {"id": r["id"], "src": f"dpo_{kind}", "prompt": r["prompt"], "chosen": best["text"], "rejected": rej["text"]}); stats[kind]["dpo"] += 1

for name, f in outs.items():
    f.close(); os.replace(os.path.join(out_dir, name + ".tmp"), os.path.join(out_dir, name + ".jsonl"))
res = {k: {**dict(v), "correct_of_K_histogram": hist[k]} for k, v in stats.items()}
json.dump({"K": K, "shards": sorted(os.path.basename(d)[:-5] for d in glob.glob(os.path.join(src_dir, "*.done"))), "kinds": res}, open(os.path.join(out_dir, "SELECT_STATS.json"), "w"), indent=1)
print(json.dumps(res))
