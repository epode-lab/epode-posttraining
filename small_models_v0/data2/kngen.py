#!/usr/bin/env python3
"""Knowledge / commonsense exam data from TRAIN splits only, answered by the teacher with the gold answer given.

  build    -> download train splits (+ the eval splits used by lm-eval, for 13-gram decontamination) -> kngen.req.jsonl
  assemble -> keep replies whose stated answer equals the gold option; training rows hold only the question (never the gold hint)
"""
import argparse, json, random, re, string, sys

D = "/opt/epode_data2"
CACHE = "/opt/epode_evaldata/hfcache"
L = string.ascii_uppercase
N = 13


def grams(t):
    w = re.findall(r"[a-z0-9]+", t.lower())
    g = {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}
    cj = "".join(re.findall(r"[一-鿿]", t))
    g |= {"c" + cj[i:i + N] for i in range(len(cj) - N + 1)}
    return g


def load(name, conf, split):
    from datasets import load_dataset
    try:
        return load_dataset(name, conf, split=split, cache_dir=CACHE)
    except Exception as e:
        print("SKIP", name, conf, split, repr(e)[:160], flush=True)
        return []


def items():
    out, evals = [], []
    add = lambda src, q, opts, gold, lang="en", ctx=None: out.append(dict(src=src, q=q, opts=list(opts), gold=int(gold), lang=lang, ctx=ctx))
    for conf in ("ARC-Easy", "ARC-Challenge"):
        for r in load("allenai/ai2_arc", conf, "train"):
            if r["answerKey"] in r["choices"]["label"]:
                add("arc", r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
        evals += [r["question"] for r in load("allenai/ai2_arc", conf, "test")]
    for r in load("allenai/openbookqa", "main", "train"):
        add("obqa", r["question_stem"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
    evals += [r["question_stem"] for r in load("allenai/openbookqa", "main", "test")]
    for r in load("allenai/sciq", None, "train"):
        opts = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
        perm = random.Random(r["question"]).sample(range(4), 4)
        add("sciq", r["question"], [opts[i] for i in perm], perm.index(3), ctx=r["support"] or None)
    evals += [r["question"] for r in load("allenai/sciq", None, "test")]
    for r in load("tau/commonsense_qa", None, "train"):
        if r["answerKey"]:
            add("csqa", r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
    for r in load("allenai/qasc", None, "train"):
        if r["answerKey"]:
            add("qasc", r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
    for r in list(load("allenai/winogrande", "winogrande_xl", "train"))[:15000]:
        add("winogrande", r["sentence"] + "\nWhich option correctly fills the blank (_)?", [r["option1"], r["option2"]], int(r["answer"]) - 1)
    evals += [r["sentence"] for r in load("allenai/winogrande", "winogrande_xl", "validation")]
    for r in list(load("Rowan/hellaswag", None, "train"))[:15000]:
        add("hellaswag", f"What is the most likely continuation?\n{r['ctx']}", r["endings"], int(r["label"]))
    evals += [r["ctx"] for r in load("Rowan/hellaswag", None, "validation")]
    for r in load("google/boolq", None, "train"):
        add("boolq", r["question"].rstrip("?") + "?", ["No", "Yes"], int(r["answer"]), ctx=r["passage"])
    evals += [r["question"] + " " + r["passage"] for r in load("google/boolq", None, "validation")]
    # PIQA skipped: its hub loader needs remote code execution (not run on this shared host)
    aux = list(load("cais/mmlu", "auxiliary_train", "train"))
    random.Random(7).shuffle(aux)
    for r in aux[:40000]:
        r = r.get("train", r)
        add("mmlu_aux", r["question"], r["choices"], int(r["answer"]))
    evals += [r["question"] for r in load("cais/mmlu", "all", "test")]
    for r in load("dataset-org/c3", "mixed", "train") or []:
        ctx = "\n".join(r["documents"])
        for q, ch, a in zip(r["questions"]["question"], r["questions"]["choice"], r["questions"]["answer"]):
            if a in ch:
                add("c3", q, ch, ch.index(a), lang="zh", ctx=ctx)
    return out, evals


TEACH = {"en": ("Here is a question{ctxnote} with answer options. The correct answer is {gold_letter}. {gold_text}\n\n{block}\n\n"
                "Write the reply a knowledgeable assistant would give to this question: one to three short sentences of reasoning or "
                "relevant facts, then a final line exactly of the form \"Answer: {gold_letter}\". Do not mention that you were told the "
                "answer."),
         "zh": ("下面是一道选择题{ctxnote}。正确答案是 {gold_letter}。{gold_text}\n\n{block}\n\n请以知识渊博的助手的口吻回答这道题：先用一到三句话简要说明理由或相关知识，"
                "最后单独一行写“答案：{gold_letter}”。不要提到你事先知道答案。")}


def render_q(it, rng):
    opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(it["opts"]))
    ctx = (("Passage:\n" if it["lang"] == "en" else "材料：\n") + it["ctx"] + "\n\n") if it.get("ctx") else ""
    if it["lang"] == "zh":
        return f"{ctx}{it['q']}\n{opts}"
    tail = rng.choice(["", "", "\nExplain briefly.", "\nChoose the correct option."])
    return f"{ctx}{it['q']}\n{opts}{tail}"


def build(seed):
    rng = random.Random(seed)
    its, evals = items()
    bad = set()
    for e in evals:
        if isinstance(e, str):
            bad |= grams(e)
    reqs, drop = [], 0
    for i, it in enumerate(its):
        if grams(it["q"] + " " + " ".join(it["opts"])) & bad:
            drop += 1; continue
        user = render_q(it, rng)
        g = L[it["gold"]]
        t = TEACH[it["lang"]].format(ctxnote=(" (with a passage)" if it["lang"] == "en" else "（附材料）") if it.get("ctx") else "",
                                     gold_letter=g, gold_text=f"({it['opts'][it['gold']]})", block=user)
        reqs.append(dict(id=f"kn{i:06d}", src=it["src"], lang=it["lang"], gold=g, user=user, max_new=300,
                         messages=[{"role": "user", "content": t}]))
    with open(f"{D}/kngen.req.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("requests", len(reqs), "decontam_dropped", drop, Counter(r["src"] for r in reqs))


def assemble():
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/kngen.req.jsonl")}
    out = open(f"{D}/kngen_verified.jsonl", "w")
    from collections import Counter
    st = Counter()
    for l in open(f"{D}/kngen.out.jsonl"):
        o = json.loads(l); q = reqs[o["id"]]; a = o["outputs"][0].strip()
        m = re.findall(r"(?:Answer|答案)\s*[:：]\s*\(?([A-Z])\)?", a)
        ok = o["finish"][0] == "stop" and m and m[-1] == q["gold"] and not re.search(r"(told|given|提示|事先)", a)
        st[q["src"] + (":ok" if ok else ":bad")] += 1
        if ok:
            out.write(json.dumps(dict(id="kn_" + o["id"], source="teacher_exam_train_v1:" + q["src"], category="knowledge", language=q["lang"],
                                      messages=[{"role": "user", "content": q["user"]}, {"role": "assistant", "content": a}]),
                                 ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(st.items()))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "assemble"])
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()
    build(a.seed) if a.mode == "build" else assemble()
