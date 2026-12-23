#!/usr/bin/env python3
"""Length-aware preference pairs (round 3 for Note): fix under-writing without bringing repetition back.

Diagnosis (IFEval, S4 -> R1 -> R2): median reply 118 -> 96 -> 71 words; "at least N words" prompts answered too short in
24/34 -> 24/34 -> 31/34; number_paragraphs 15 -> 19 -> 7, number_highlighted_sections 65 -> 52 -> 42. The anti-repetition
rounds capped chosen replies at 700 chars, so "chosen" was almost always shorter than "rejected" and the model learned
"shorter wins". Here chosen length follows the request, and pairs whose length gap is unrelated to the failure are dropped.

Buckets (target share of the final set):
  long   30%  explicit long-form / length-constrained requests; rejected = student reply that is under length, fails the
              length check, stops early, or loops; plus some synthetic early-stop pairs (chosen cut at a paragraph break)
  cons   25%  verified single-turn format / keyword constraints (no length ids); rejected = student reply failing the
              official IFEval checker, kept only when 0.5 <= len(rejected) / len(chosen) <= 2
  rep    20%  long-form chat with clean teacher replies up to 3000 chars (no 700 cap); rejected = looping / non-stopping reply
  multi  10%  verified multi-turn constraint stacking; rejected = student fails the cumulative constraints on the last turn
  replay 15%  math (student final answer differs from the teacher's) and code (student code missing / unparsable / cut off,
              plus synthetic truncated-code pairs)
All prompts come from the training side (train-pool requests and ifgen compositions); no IFEval / benchmark items.

  build NAME MODEL [SCALE]  -> pairs_NAME.prompts.jsonl, pairs_NAME.gen_in.jsonl (student greedy, max_new 1536)
  assemble NAME TOTAL       -> pairs_NAME.jsonl with the bucket mix above
"""
import ast, json, os, random, re, sys
from collections import Counter

sys.path.insert(0, "/opt/epode_ev2/code/ev2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from antirep import soft_rep  # noqa: E402

D = "/opt/epode_data2"
SHARE = {"long": .30, "cons": .25, "rep": .20, "multi": .10, "replay": .15}
LEN_IDS = {"length_constraints:number_words", "length_constraints:number_paragraphs", "length_constraints:number_sentences",
           "length_constraints:nth_paragraph_first_word"}
LONG_RE = re.compile(r"(\b(essay|story|article|blog post|report|in detail|detailed|comprehensive|at least \d+ (words|paragraphs|sentences)|"
                     r"\d{3,4}[- ]words?|step[- ]by[- ]step guide|cover letter|speech)\b|详细|不少于\s*\d+\s*字|\d{3,4}\s*字|文章|作文|故事|报告|演讲稿|全面)",
                     re.I)


def clean(ch):
    from tasks import rep_abnormal
    return ch.strip() and not rep_abnormal(ch) and not soft_rep(ch) and "<think>" not in ch


def ifv():
    req = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/ifgen.req.jsonl")}
    for l in open(f"{D}/ifgen_verified.jsonl"):
        r = json.loads(l); q = req[r["id"][4:]]; t = len(r["messages"]) // 2
        msgs = [m for m in r["messages"][:-1] if m["role"] != "system"]  # eval prompts have no system hint
        yield dict(messages=msgs, chosen=r["messages"][-1]["content"], checks=q["checks"][t - 1], first=q["user_turns"][0], turns=t)


def need_long(checks):
    for c in checks:
        k = c["kwargs"] or {}
        if c["id"] == "length_constraints:number_words" and k.get("relation") == "at least" and k.get("num_words", 0) >= 100:
            return True
        if c["id"] == "length_constraints:number_paragraphs" and k.get("num_paragraphs", 0) >= 4:
            return True
        if c["id"] == "length_constraints:number_sentences" and k.get("relation") == "at least" and k.get("num_sentences", 0) >= 8:
            return True
    return False


def final_ans(s):
    b = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", s)
    if b:
        return re.sub(r"\s|\$|\\,|,", "", b[-1])
    m = re.findall(r"(?:answer is|Answer\s*[:：]|答案\s*[是为:：])\s*\$?([-−]?\d[\d,]*(?:\.\d+)?)", s)
    if m:
        return m[-1].replace(",", "").replace("−", "-")
    n = re.findall(r"[-−]?\d[\d,]*(?:\.\d+)?", s)
    return n[-1].replace(",", "").replace("−", "-") if n else None


def py_blocks(s):
    return re.findall(r"```(?:python|py)\n(.*?)```", s, flags=re.S)


def parses(code):
    try:
        ast.parse(code); return True
    except Exception:
        return False


def cut_para(ch, rng, lo=.3, hi=.55):
    """Chosen cut at a paragraph (else sentence) boundary between lo and hi of its length: a plausible early stop."""
    cuts = [m.end() for m in re.finditer(r"\n\s*\n", ch)] or [m.end() for m in re.finditer(r"(?<=[。！？.!?])\s+", ch)]
    cuts = [c for c in cuts if lo * len(ch) <= c <= hi * len(ch)]
    return ch[:rng.choice(cuts)].rstrip() if cuts else None


def build(name, model, scale=1.0, seed=20261129):
    rng = random.Random(seed)
    n = lambda k: int(k * scale)
    used = set()
    for fn in (f"{D}/qp/qp.req.jsonl", f"{D}/pairs_antirep_{model}.prompts.jsonl", f"{D}/pairs_antirep2_{model}.prompts.jsonl"):
        if os.path.exists(fn):
            used |= {json.loads(l)["messages"][0]["content"] for l in open(fn)}
    long_if, cons, multi = [], [], []
    for s in ifv():
        ids = {c["id"] for c in s["checks"]}
        if s["turns"] > 1:
            multi.append(s)
        elif need_long(s["checks"]):
            long_if.append(s)
        elif not ids & LEN_IDS:
            cons.append(s)
    long_chat, rep_chat, math, code = [], [], [], []
    for l in open(f"{D}/mix/s2_{model}/src/train.jsonl"):
        r = json.loads(l); m = r["messages"]; c = r.get("category")
        if m[-1]["role"] != "assistant" or m[0]["content"] in used or sum(len(x["content"]) for x in m[:-1]) > 6000:
            continue
        ch = m[-1]["content"]
        if not clean(ch):
            continue
        s = dict(messages=m[:-1], chosen=ch)
        last_user = [x["content"] for x in m if x["role"] == "user"][-1]
        if c in ("chat", "instruction", "reading", "knowledge", "logic"):
            if LONG_RE.search(last_user) and 900 <= len(ch) <= 3500:
                long_chat.append(s)
            elif 300 <= len(ch) <= 3000:
                rep_chat.append(s)
        elif c == "math" and len(ch) <= 3000 and final_ans(ch):
            math.append(s)
        elif c == "code" and len(ch) <= 3500 and py_blocks(ch) and all(parses(b) for b in py_blocks(ch)):
            code.append(s)
    pools = dict(long_if=(long_if, n(3000)), long_chat=(long_chat, n(4000)), cons=(cons, n(4500)), rep=(rep_chat, n(6000)),
                 multi=(multi, n(2500)), math=(math, n(1500)), code=(code, n(1500)))
    pick = []
    for k, (v, want) in pools.items():
        rng.shuffle(v)
        for s in v[:want]:
            s["src"] = k; pick.append(s)
    rng.shuffle(pick)
    with open(f"{D}/pairs_{name}.prompts.jsonl", "w") as f, open(f"{D}/pairs_{name}.gen_in.jsonl", "w") as g:
        for i, s in enumerate(pick):
            s["id"] = f"la{i:06d}"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            g.write(json.dumps(dict(id=s["id"], messages=s["messages"], max_new=1536), ensure_ascii=False) + "\n")
    print("LAPO_BUILD", json.dumps(dict(picked=dict(Counter(s["src"] for s in pick)), pools={k: len(v) for k, (v, _) in pools.items()},
                                        total=len(pick))))


def judge(s, y, fin):
    """-> (bucket, why) for a real failure, else (bucket, None)."""
    from tasks import rep_abnormal, score_ifeval_like
    src, ch = s["src"], s["chosen"]
    bucket = {"long_if": "long", "long_chat": "long", "cons": "cons", "rep": "rep", "multi": "multi", "math": "replay",
              "code": "replay"}[src]
    if fin != "stop":
        return bucket, "no_stop"
    if rep_abnormal(y):
        return bucket, "repetition"
    if soft_rep(y):
        return bucket, "soft_repetition"
    if not y.strip():
        return bucket, "empty"
    if src in ("long_if", "cons", "multi"):
        doc = dict(key=0, prompt=s["first"], instruction_id_list=[c["id"] for c in s["checks"]], kwargs=[c["kwargs"] for c in s["checks"]])
        try:
            ok = score_ifeval_like(doc, y)["prompt_level_strict_acc"]
        except Exception:
            return bucket, None
        if ok:
            return bucket, None
        if src != "long_if" and not .5 <= len(y) / max(1, len(ch)) <= 2:
            return bucket, None  # length gap unrelated to the failed constraint: drop
        if src == "long_if" and len(y) >= len(ch):
            return bucket, None  # failed for another reason while not shorter: not a length pair
        return bucket, "constraint" if src != "long_if" else "under_length"
    if src == "long_chat":
        return bucket, ("short" if len(y) < .45 * len(ch) else None)
    if src == "rep":
        return bucket, ("ramble" if len(y) > 3 * len(ch) and len(y) > 1500 else None)
    if src == "math":
        a, b = final_ans(y), final_ans(ch)
        return bucket, ("wrong_answer" if a != b else None)
    if src == "code":
        bl = py_blocks(y)
        if not bl or not all(parses(b) for b in bl):
            return bucket, "broken_code"
        return bucket, None
    return bucket, None


def assemble(name, total, seed=7):
    rng = random.Random(seed)
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{name}.prompts.jsonl")}
    by, st = {k: [] for k in SHARE}, Counter()
    syn = {"long": [], "replay": [], "rep": []}
    for l in open(f"{D}/pairs_{name}.gen_out.jsonl"):
        o = json.loads(l); s = P[o["id"]]; y = o["outputs"][0]
        b, why = judge(s, y, o["finish"][0])
        st[f"{s['src']}:{why or 'ok'}"] += 1
        if why:
            by[b].append(dict(id=o["id"], kind=f"{b}:{why}", messages=s["messages"], chosen=s["chosen"], rejected=y))
        if s["src"] == "long_chat":  # synthetic early stop: the same reply cut at a paragraph break
            r = cut_para(s["chosen"], rng)
            if r:
                syn["long"].append(dict(id=o["id"] + "t", kind="long:early_stop", messages=s["messages"], chosen=s["chosen"], rejected=r))
        if s["src"] == "code":
            m = re.search(r"```(?:python|py)\n(.*?)```", s["chosen"], flags=re.S)
            lines = m.group(1).splitlines() if m else []
            if len(lines) >= 8:
                k = rng.randint(len(lines) // 3, 2 * len(lines) // 3)
                r = s["chosen"][:m.start(1)] + "\n".join(lines[:k])
                syn["replay"].append(dict(id=o["id"] + "t", kind="replay:truncated_code", messages=s["messages"], chosen=s["chosen"],
                                          rejected=r))
    old = os.environ.get("LAPO_REP_FILL")  # earlier anti-repetition pairs (loops / no stop only) top up the rep bucket
    if old and os.path.exists(old):
        fill = [json.loads(l) for l in open(old)]
        syn["rep"] = [dict(r, kind="rep:prev_" + r["kind"]) for r in fill if r["kind"] in ("repetition", "soft_repetition", "no_stop")]
    rows, got = [], {}
    for b, share in SHARE.items():
        want = int(total * share); v = by[b]; rng.shuffle(v)
        take = v[:want]
        if b in syn and len(take) < want:  # synthetic / earlier pairs fill at most 40% (rep: 60%) of the bucket
            s = syn[b]; rng.shuffle(s)
            take += s[:min(want - len(take), int((.6 if b == "rep" else .4) * want))]
        got[b] = dict(Counter(r["kind"] for r in take)); rows += take
    rng.shuffle(rows)
    with open(f"{D}/pairs_{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    ratio = sorted(len(r["chosen"]) / max(1, len(r["rejected"])) for r in rows)
    print("LAPO_STATS", json.dumps(dict(sorted(st.items()))))
    print("LAPO_PAIRS", name, len(rows), json.dumps(got), "median chosen/rejected chars",
          round(ratio[len(ratio) // 2], 2) if ratio else None, "share chosen longer", round(sum(x > 1 for x in ratio) / max(1, len(ratio)), 2))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
    else:
        assemble(sys.argv[2], int(sys.argv[3]))
