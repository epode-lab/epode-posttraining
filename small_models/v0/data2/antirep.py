#!/usr/bin/env python3
"""Anti-repetition distillation pairs .

The earlier self-failure rounds sampled the student with max_new 640, but the P0 suites showed repetition mainly in LONG answers
(WildBench / Arena-Hard / FollowBench, up to 1536 tokens). This round samples the student greedily with a long budget on long-form
train-pool requests and turns every looping / unfinished / rambling reply into a pair against a clean, concise teacher reply.

  build NAME MODEL N CAP  -> prompts from the model's own S2 mix (chat / instruction / reading / knowledge / logic; single and
                             multi-turn) whose teacher reply is clean (no repetition), complete and <= CAP chars; gen requests
                             with max_new 1536. Prompts used by the qp round are excluded. No evaluation prompts.
  assemble NAME           -> pairs: rejected = student reply that repeats (rep_abnormal or repeated lines/sentences), does not
                             stop, or rambles (> 3x the teacher length and > 1200 chars); chosen = the teacher reply.
"""
import json, random, re, sys
from collections import Counter

sys.path.insert(0, "/opt/epode_ev2/code/ev2")
D = "/opt/epode_data2"


def units(s):
    parts = re.split(r"(?<=[。！？!?\.])\s+|\n+", s)
    return [re.sub(r"\W+", "", p.lower()) for p in parts if len(re.sub(r"\W+", "", p)) >= 8]


def phrase_rep(s):
    """Phrase-level loops inside lines (e.g. "我哭着，像被……。我哭着，像被……"): share of repeated n-grams
    (4-char Chinese / 4-word otherwise) among all n-grams, texts with >= 40 n-grams. Threshold 0.30 flags <= 0.8% of teacher
    replies but 7.7-13% of student long answers (calibrated on the first 8,192 Note / Verse answers)."""
    zh = len(re.findall(r"[一-鿿]", s)) > len(s) * 0.3
    t = re.sub(r"\s+", "", s) if zh else s.lower().split()
    n = 4
    g = [tuple(t[i:i + n]) for i in range(max(0, len(t) - n + 1))]
    if len(g) < 40:
        return False
    c = Counter(g)
    return sum(v - 1 for v in c.values() if v > 1) / len(g) >= 0.30


def soft_rep(s):
    """Repeated lines / sentences (any unit 3+ times, or >= 25% of units are repeats) or phrase-level loops.
    Code blocks are removed first: legitimate code repeats lines and tokens (e.g. several plt.* calls), which is not a loop."""
    s = re.sub(r"```.*?(```|$)", " ", s, flags=re.S)
    u = units(s)
    if len(u) >= 4:
        c = Counter(u)
        if max(c.values()) >= 3 or sum(v - 1 for v in c.values()) / len(u) >= 0.25:
            return True
    return phrase_rep(s)


def build(name, model, n, cap, seed=20261128):
    from tasks import rep_abnormal
    rng = random.Random(seed)
    used = set()
    try:
        used = {json.loads(l)["messages"][0]["content"] for l in open(f"{D}/qp/qp.req.jsonl")}
    except FileNotFoundError:
        pass
    pool = []
    for l in open(f"{D}/mix/s2_{model}/src/train.jsonl"):
        r = json.loads(l)
        if r.get("category") not in ("chat", "instruction", "reading", "knowledge", "logic"):
            continue
        m = r["messages"]
        if m[-1]["role"] != "assistant" or m[0]["content"] in used:
            continue
        ch = m[-1]["content"]
        if not ch.strip() or len(ch) > cap or rep_abnormal(ch) or soft_rep(ch) or "<think>" in ch:
            continue
        if sum(len(x["content"]) for x in m[:-1]) > 6000:
            continue
        pool.append(dict(kind=r["category"], messages=m[:-1], chosen=ch))
    rng.shuffle(pool)
    pick = pool[:n]
    with open(f"{D}/pairs_{name}.prompts.jsonl", "w") as f, open(f"{D}/pairs_{name}.gen_in.jsonl", "w") as g:
        for i, s in enumerate(pick):
            s["id"] = f"ar{i:06d}"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            g.write(json.dumps(dict(id=s["id"], messages=s["messages"], max_new=1536), ensure_ascii=False) + "\n")
    print("ANTIREP_BUILD", json.dumps(dict(Counter(s["kind"] for s in pick), total=len(pick), pool=len(pool), cap=cap)))


def assemble(name):
    from tasks import rep_abnormal
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{name}.prompts.jsonl")}
    st = Counter(); n = 0
    with open(f"{D}/pairs_{name}.jsonl", "w") as out:
        for l in open(f"{D}/pairs_{name}.gen_out.jsonl"):
            o = json.loads(l); s = P[o["id"]]; y = o["outputs"][0]; ch = s["chosen"]
            if soft_rep(ch):
                st["chosen_repetitive_skip"] += 1; continue
            if o["finish"][0] != "stop":
                why = "no_stop"
            elif rep_abnormal(y):
                why = "repetition"
            elif soft_rep(y):
                why = "soft_repetition"
            elif len(y) > 3 * len(ch) and len(y) > 1200:
                why = "ramble"
            else:
                why = None
            st[why or "ok"] += 1
            if why:
                out.write(json.dumps(dict(id=o["id"], kind=why, messages=s["messages"], chosen=ch, rejected=y), ensure_ascii=False) + "\n")
                n += 1
    tot = sum(st.values())
    print("ANTIREP_PAIRS", name, n, json.dumps(dict(st)), "fail_rate", round(100 * n / max(1, tot), 1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        assemble(sys.argv[2])
