#!/usr/bin/env python3
"""On-policy preference pairs: the student's own failures (rejected) vs verified teacher replies (chosen).

  build NAME N     -> prompts with known-good teacher replies (IF-verified, behaviour, knowledge, distilled chat), gen requests
  assemble NAME    -> after the student's greedy generations: keep pairs where the student reply is a real failure
Failure types: no natural stop, abnormal repetition, copying the request, violated checkable constraints, wrong MC answer.
No evaluation prompts are used (all prompts come from training-side generations of the train pool).
"""
import json, random, re, sys
from collections import Counter

sys.path.insert(0, "/opt/epode_ev2/code/ev2")
D = "/opt/epode_data2"


def grams(s):
    s = re.sub(r"\s+", " ", s.lower()); zh = len(re.findall(r"[一-鿿]", s)) > len(s) * 0.3
    u = list(s) if zh else s.split(); n = 8 if zh else 4
    return {tuple(u[i:i + n]) for i in range(max(0, len(u) - n + 1))}


def copy_frac(ctx, out):
    g = grams(out)
    return len(g & grams(ctx)) / len(g) if g else 0.0


def build(name, n, seed=20261127, max_new=640):
    rng = random.Random(seed)
    srcs = []
    import os
    ifreq = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/ifgen.req.jsonl")}
    for l in (open(f"{D}/ifgen_verified.jsonl") if os.path.exists(f"{D}/ifgen_verified.jsonl") else []):
        r = json.loads(l); q = ifreq[r["id"][4:]]
        t = len(r["messages"]) // 2
        srcs.append(dict(kind="if", messages=r["messages"][:-1], chosen=r["messages"][-1]["content"], checks=q["checks"][t - 1],
                         first=q["user_turns"][0]))
    for l in open(f"{D}/behavior/behavior_v1.jsonl"):
        r = json.loads(l)
        if r["loss"][-1] == 1:
            srcs.append(dict(kind="behavior", messages=r["messages"][:-1], chosen=r["messages"][-1]["content"]))
    for l in (open(f"{D}/kngen_verified.jsonl") if os.path.exists(f"{D}/kngen_verified.jsonl") else []):
        r = json.loads(l)
        gold = re.findall(r"(?:Answer|答案)\s*[:：]\s*\(?([A-Z])", r["messages"][-1]["content"])[-1]
        srcs.append(dict(kind="knowledge", messages=r["messages"][:-1], chosen=r["messages"][-1]["content"], gold=gold))
    import glob
    for fn in glob.glob(f"{D}/distill*_teacher.jsonl"):
        for l in open(fn):
            r = json.loads(l)
            if r["category"] in ("chat", "reading", "instruction", "knowledge", "safety"):
                srcs.append(dict(kind="chat_" + r["category"], messages=r["messages"][:-1], chosen=r["messages"][-1]["content"]))
    by = {}
    for s in srcs:
        by.setdefault(s["kind"].split("_")[0], []).append(s)
    share = {"if": .35, "behavior": .25, "chat": .30, "knowledge": .10}
    if "if" not in by:  # pilot before the verified IF / knowledge data exist
        share = {"behavior": .45, "chat": .55}
    pick = []
    for k, v in by.items():
        rng.shuffle(v); pick += v[:int(n * share.get(k, .1))]
    rng.shuffle(pick)
    with open(f"{D}/pairs_{name}.prompts.jsonl", "w") as f, open(f"{D}/pairs_{name}.gen_in.jsonl", "w") as g:
        for i, s in enumerate(pick):
            s["id"] = f"p{i:06d}"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            g.write(json.dumps(dict(id=s["id"], messages=s["messages"], max_new=max_new), ensure_ascii=False) + "\n")
    print(json.dumps(dict(Counter(s["kind"] for s in pick), total=len(pick))))


def assemble(name):
    from tasks import rep_abnormal, score_ifeval_like
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{name}.prompts.jsonl")}
    st = Counter(); out = open(f"{D}/pairs_{name}.jsonl", "w")
    for l in open(f"{D}/pairs_{name}.gen_out.jsonl"):
        o = json.loads(l); s = P[o["id"]]; y = o["outputs"][0]; ch = s["chosen"]
        if rep_abnormal(ch) or not ch.strip():
            continue
        ctx = " ".join(m["content"] for m in s["messages"] if m["role"] == "user")
        why = None
        if o["finish"][0] != "stop":
            why = "no_stop"
        elif rep_abnormal(y):
            why = "repetition"
        elif not y.strip():
            why = "empty"
        elif s["kind"] != "if" and copy_frac(ctx, y) > 0.5 and copy_frac(ctx, ch) < 0.3:
            why = "copy"
        elif s["kind"] == "if":
            doc = dict(key=0, prompt=s["first"], instruction_id_list=[c["id"] for c in s["checks"]], kwargs=[c["kwargs"] for c in s["checks"]])
            try:
                if not score_ifeval_like(doc, y)["prompt_level_strict_acc"]:
                    why = "constraint"
            except Exception:
                why = None
        elif s["kind"] == "knowledge":
            m = re.findall(r"(?:Answer|答案)\s*[:：]?\s*\(?([A-Z])\b", y)
            if not m or m[-1] != s["gold"]:
                why = "wrong_answer"
        st[s["kind"].split("_")[0] + ":" + (why or "ok")] += 1
        if why:
            out.write(json.dumps(dict(id=o["id"], kind=why, messages=s["messages"], chosen=ch, rejected=y), ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(st.items())), ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        import os
        build(sys.argv[2], int(sys.argv[3]), seed=int(os.environ.get("PAIR_SEED", "20261127")))
    else:
        assemble(sys.argv[2])
