#!/usr/bin/env python3
"""gen_rag_mem_pro.py OUT_JSONL HELDOUT_JSON (A40, 2026-12-09): free, programmatic SFT data for RAG, memory and professional knowledge
Train splits only; held-out tasks
from validation splits / another seed.
RAG (documents given in the system or user message, numbered [1]..[k], relevant + distractors; answer grounded, cites [k], says so when
the documents do not contain the answer):
  rag_squad   SQuAD v2 train: gold passage + 2-4 distractor passages (other articles / Britannica 1911), 1-3 questions per conversation,
              unanswerable questions -> "the documents don't say"
  rag_hotpot  HotpotQA train: 2 gold paragraphs + 2-3 distractors, multi-hop, cites both
  rag_pubmed  PubMedQA pqa_artificial: abstract sections as documents (+ distractor abstracts), answer = yes/no + the long answer
  rag_sciq    SciQ train: the support passage among distractors, short answer with a one-line explanation
Memory:
  mem_conv    a user states 2-4 personal facts early, 3-7 unrelated exchanges follow (real short Q&A pairs), then requests that depend on
              the facts; the assistant uses them without being reminded
  mem_tool    save_memory / search_memory tools: "remember that ..." -> save; a later session -> search -> personalised answer
  mem_profile facts injected in the system prompt ("What you know about the user"), used naturally
Professional:
  pro_medmcqa MedMCQA train with explanations -> direct open answer: the correct option + a short explanation (no letters, no options)
  pro_scienceqa ScienceQA train (text-only) -> answer + the lecture/solution as a short explanation"""
import glob, json, random, re, sys
import pyarrow.parquet as pq
OUT, HELD = sys.argv[1:3]
H = "/opt/hf_home/hub"
BOILER = re.compile(r"(?i)\b(as an ai|language model|i hope this helps|great question|feel free to|let me know if you)\b")


def rows(pattern):
    out = []
    for f in sorted(glob.glob(pattern)): out += pq.read_table(f).to_pylist()
    return out


RAG_SYS = ["Answer the user's question using the documents below. Cite the documents you use like [1]. If they don't contain the answer, say so.",
           "You are a research assistant. Use only the retrieved documents to answer, cite them as [n], and say plainly when the answer isn't there.",
           "Retrieved context is provided below. Ground your answer in it, cite sources with [n], and don't make things up."]
NOT_IN = ["The documents don't say.", "That isn't covered in the documents I have.", "I can't find that in the provided documents.",
          "None of the documents mention that.", "The sources here don't answer that."]


def doc_block(docs):
    return "\n\n".join(f"[{i + 1}] {t}: {txt.strip()}" for i, (t, txt) in enumerate(docs))


def rag_conv(rnd, docs, qas):
    """docs: [(title, text)], gold indices inside qas; qas: [(question, answer_text or None, [gold doc idx])]"""
    block = doc_block(docs); sysm = rnd.choice(RAG_SYS)
    if rnd.random() < 0.5:
        msgs = [{"role": "system", "content": sysm + "\n\nDocuments:\n" + block}]
        first_prefix = ""
    else:
        msgs = [{"role": "system", "content": sysm}]
        first_prefix = "Context:\n" + block + "\n\nQuestion: "
    for k, (q, a, gold) in enumerate(qas):
        msgs.append({"role": "user", "content": (first_prefix if k == 0 else "") + q.strip()})
        if a is None: msgs.append({"role": "assistant", "content": rnd.choice(NOT_IN)})
        else:
            cite = "".join(f"[{g + 1}]" for g in gold)
            a = a.strip(); a = a[0].upper() + a[1:] if a else a
            msgs.append({"role": "assistant", "content": a.rstrip(".") + ". " + cite if not a.endswith(("]", "?")) else a})
    return msgs


def build(split, seed, n):
    rnd = random.Random(seed); out = []
    EB = []
    for i, l in enumerate(open(glob.glob(f"{H}/datasets--britannica11--eb1911/snapshots/*/articles.jsonl")[0])):
        if i % 50: continue
        try: r = json.loads(l)
        except Exception: continue
        t = re.sub(r"[#*_\[\]()>|]+", " ", r.get("markdown") or "")
        t = re.sub(r"\s+", " ", t).strip()
        if 300 < len(t) and r.get("title"): EB.append((r["title"].title(), t[:700]))
        if len(EB) > 6000: break
    # ---- SQuAD
    SQ = rows(f"{H}/datasets--rajpurkar--squad_v2/snapshots/*/squad_v2/{'train' if split == 'train' else 'validation'}-*.parquet")
    by = {}
    for r in SQ: by.setdefault(r["context"], []).append(r)
    ctxs = list(by.items()); rnd.shuffle(ctxs)
    for ctx, qs in ctxs[:n["squad"]]:
        title = qs[0]["title"].replace("_", " ")
        dis = [(c2[1][0]["title"].replace("_", " "), c2[0]) for c2 in rnd.sample(ctxs, 3) if c2[1][0]["title"] != qs[0]["title"]][:rnd.randint(1, 2)]
        dis += rnd.sample(EB, rnd.randint(1, 2))
        docs = dis + [(title, ctx)]; rnd.shuffle(docs); g = [i for i, d in enumerate(docs) if d[1] == ctx][0]
        sel = rnd.sample(qs, min(len(qs), rnd.randint(1, 3)))
        out.append(("rag_squad", rag_conv(rnd, docs, [(q["question"], q["answers"]["text"][0] if q["answers"]["text"] else None, [g]) for q in sel])))
    # ---- HotpotQA
    import ast
    HP = rows(f"{H}/datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/{'train' if split == 'train' else 'validation'}-*.parquet"); rnd.shuffle(HP)
    for r in HP[:n["hotpot"]]:
        c = ast.literal_eval(r["context"]) if isinstance(r["context"], str) else r["context"]
        sf = ast.literal_eval(r["supporting_facts"]) if isinstance(r["supporting_facts"], str) else r["supporting_facts"]
        titles, sents = list(c["title"]), list(c["sentences"]); gs = set(sf["title"])
        gold = [i for i, t in enumerate(titles) if t in gs]; other = [i for i in range(len(titles)) if i not in gold]
        if len(gold) < 2 or len(other) < 3: continue
        sel = gold[:2] + rnd.sample(other, rnd.randint(2, 3)); rnd.shuffle(sel)
        docs = [(titles[i], "".join(sents[i])) for i in sel]; gi = [k for k, i in enumerate(sel) if i in gold]
        a = r["answer"].strip(); a = {"yes": "Yes", "no": "No"}.get(a.lower(), a)
        out.append(("rag_hotpot", rag_conv(rnd, docs, [(r["question"], a, gi)])))
    # ---- PubMedQA (artificial for train; the labelled 1k set is a benchmark and is never used)
    if split == "train":
        PM = rows(f"{H}/datasets--qiaojin--PubMedQA/snapshots/*/pqa_artificial/train-*.parquet"); rnd.shuffle(PM)
        for r in PM[:n["pubmed"]]:
            ctx = " ".join(r["context"]["contexts"]) if isinstance(r["context"], dict) else str(r["context"])
            if len(ctx) > 2200: continue
            others = [p for p in rnd.sample(PM, 2) if p is not r]
            docs = [("Abstract", ctx)] + [("Abstract", (" ".join(p["context"]["contexts"]))[:900]) for p in others]
            rnd.shuffle(docs); g = [i for i, d in enumerate(docs) if d[1] == ctx][0]
            ans = f"{r['final_decision'].capitalize()}. {r['long_answer'].strip()}"
            out.append(("rag_pubmed", rag_conv(rnd, docs, [(r["question"], ans, [g])])))
    # ---- SciQ
    SC = rows(f"{H}/datasets--allenai--sciq/snapshots/*/data/{'train' if split == 'train' else 'validation'}-*.parquet"); rnd.shuffle(SC)
    SC = [r for r in SC if len(r["support"]) > 80]
    for r in SC[:n["sciq"]]:
        dis = [("Science", p["support"]) for p in rnd.sample(SC, 2) if p is not r] + rnd.sample(EB, 1)
        docs = dis + [("Science", r["support"])]; rnd.shuffle(docs); g = [i for i, d in enumerate(docs) if d[1] == r["support"]][0]
        out.append(("rag_sciq", rag_conv(rnd, docs, [(r["question"], r["correct_answer"], [g])])))
    return out, rnd


# ---------------- memory
NAMES = ["Maya", "Leo", "Aisha", "Tom", "Sofia", "Kenji", "Priya", "Ben", "Chloe", "Omar", "Lena", "Diego", "Hannah", "Ravi", "Zoe"]
FACTS = [  # (statement, key, value-producing function, follow-up question, answer template)
    ("I'm allergic to {v}.", "allergy", ["peanuts", "shellfish", "gluten", "dairy", "eggs", "sesame"],
     ["Can you suggest a quick dinner for tonight?", "What snack should I pack for a hike?"],
     ["How about {meal} — it has no {v}, so it's safe for you.", "Try {meal}. No {v} in it, so you're fine."]),
    ("My budget for this is £{v}.", "budget", ["300", "500", "1,200", "80", "2,000"],
     ["Which option should I go for?", "Is the premium plan worth it for me?"],
     ["Within your £{v} budget, I'd go for the mid-range option.", "Given your £{v} budget, skip the premium plan unless the extras matter a lot to you."]),
    ("My daughter is {v} years old.", "child_age", ["3", "6", "9", "12", "15"],
     ["Any good books for her?", "What's a fun weekend activity we could do together?"],
     ["For a {v}-year-old, {book} is a great pick.", "At {v}, she'd probably enjoy {activity}."]),
    ("I'm vegetarian.", "diet", [""],
     ["What should I order at the steakhouse?", "Suggest a high-protein lunch."],
     ["Since you're vegetarian, go for the grilled halloumi or a mushroom dish.", "Lentil salad with feta and eggs — vegetarian and high in protein."]),
    ("I live in {v}.", "city", ["Leeds", "Toronto", "Melbourne", "Dublin", "Austin", "Lisbon"],
     ["What should I wear tomorrow?", "Any day trips worth doing nearby?"],
     ["Check the forecast for {v}, but layers are a safe bet there this time of year.", "From {v}, there are some easy day trips by train — I'd pick the nearest coast or national park."]),
    ("My deadline is {v}.", "deadline", ["Friday", "the 15th", "next Monday", "end of the month"],
     ["How should I plan my week?", "Should I start the report today?"],
     ["With the deadline on {v}, front-load the hardest part and leave a day to review.", "Yes — with {v} as the deadline, starting today gives you a buffer."]),
    ("My name is {v}.", "name", NAMES, ["What's my name again?", "Can you sign off the email with my name?"],
     ["You're {v}.", "Sure — signed: {v}."]),
    ("I'm training for a {v}.", "goal", ["5k", "half marathon", "marathon", "triathlon"],
     ["How many rest days should I take?", "What should I eat the night before?"],
     ["For {v} training, take one or two full rest days a week.", "Before a {v}, keep it simple: a carb-heavy meal you know sits well."]),
]
MEALS = ["a vegetable stir-fry with rice", "lemon chicken with roasted potatoes", "a lentil curry", "pasta with tomato and basil", "grilled fish with salad"]
BOOKS = ["'The Gruffalo'", "'Matilda'", "'Wonder'", "'Percy Jackson'", "'Holes'"]
ACTS = ["a nature trail with a picnic", "a science museum", "a baking afternoon", "a climbing wall", "a bike ride"]


def fill(t, v, rnd):
    return t.format(v=v, meal=rnd.choice(MEALS), book=rnd.choice(BOOKS), activity=rnd.choice(ACTS))


def short_pairs():
    S = glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data")[0]
    P = []
    for r in rows(f"{S}/everyday-conversations/train-*.parquet") + rows(glob.glob(f"{H}/datasets--HuggingFaceH4--no_robots/snapshots/*/data")[0] + "/train-*.parquet"):
        ms = [m for m in r["messages"] if m["role"] in ("user", "assistant")]
        for i in range(len(ms) - 1):
            if ms[i]["role"] == "user" and ms[i + 1]["role"] == "assistant" and len(ms[i + 1]["content"]) < 500 and len(ms[i]["content"]) < 300 \
                    and not BOILER.search(ms[i + 1]["content"]):
                P.append((ms[i]["content"], ms[i + 1]["content"])); break
    return P


ACK = ["Got it.", "Noted.", "Okay, good to know.", "Thanks — I'll keep that in mind.", "Understood."]


def mem_conv(rnd, pairs):
    fs = rnd.sample(FACTS, rnd.randint(2, 3)); vals = [rnd.choice(f[2]) for f in fs]
    intro = " ".join(f[0].format(v=v) for f, v in zip(fs, vals))
    msgs = [{"role": "user", "content": rnd.choice(["Quick bit of context: ", "Before we start: ", "", "FYI, "]) + intro}, {"role": "assistant", "content": rnd.choice(ACK)}]
    for q, a in rnd.sample(pairs, rnd.randint(3, 7)): msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    for f, v in rnd.sample(list(zip(fs, vals)), rnd.randint(1, len(fs))):
        k = rnd.randrange(len(f[3])); msgs += [{"role": "user", "content": f[3][k]}, {"role": "assistant", "content": fill(f[4][k], v, rnd)}]
    return msgs, [(f[1], v) for f, v in zip(fs, vals)]


MEM_TOOLS = [{"name": "save_memory", "description": "Save a fact about the user for future conversations.", "parameters": {"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]}},
             {"name": "search_memory", "description": "Search saved facts about the user.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}]
MEM_SYS = "You are a personal assistant with long-term memory tools.\nTo use tools, reply with only <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> lines. Tool results come back as <tool_result>...</tool_result>. Use a tool only when it is needed; otherwise answer directly.\nTools:\n" + "\n".join(json.dumps(t) for t in MEM_TOOLS)


def call(n, **a): return "<tool_call>" + json.dumps({"name": n, "arguments": a}) + "</tool_call>"


def mem_tool(rnd):
    f = rnd.choice(FACTS); v = rnd.choice(f[2]); stmt = f[0].format(v=v)
    if rnd.random() < 0.5:   # save
        return [{"role": "system", "content": MEM_SYS}, {"role": "user", "content": rnd.choice(["Remember this: ", "Please remember that ", "Note for later: "]) + stmt[0].lower() + stmt[1:]},
                {"role": "assistant", "content": call("save_memory", fact=stmt.replace("I'm", "User is").replace("My", "User's").replace("I ", "User "))},
                {"role": "system", "content": '<tool_result>{"status": "saved"}</tool_result>'}, {"role": "assistant", "content": rnd.choice(["Saved.", "Got it, I'll remember.", "Noted for next time."])}]
    k = rnd.randrange(len(f[3]))   # later session: search then use
    return [{"role": "system", "content": MEM_SYS}, {"role": "user", "content": f[3][k]},
            {"role": "assistant", "content": call("search_memory", query=f[1].replace("_", " "))},
            {"role": "system", "content": "<tool_result>" + json.dumps({"results": [stmt.replace("I'm", "User is").replace("My", "User's")]}) + "</tool_result>"},
            {"role": "assistant", "content": fill(f[4][k], v, rnd)}]


def mem_profile(rnd, pairs):
    fs = rnd.sample(FACTS, rnd.randint(2, 4)); vals = [rnd.choice(f[2]) for f in fs]
    prof = "\n".join("- " + f[0].format(v=v).replace("I'm", "The user is").replace("My", "The user's").replace("I live", "The user lives").replace("I ", "The user ")
                     for f, v in zip(fs, vals))
    msgs = [{"role": "system", "content": "You are a helpful assistant. What you know about the user from earlier conversations:\n" + prof +
             "\nUse this naturally when it is relevant; don't recite it."}]
    if rnd.random() < 0.5:
        q, a = rnd.choice(pairs); msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    f, v = rnd.choice(list(zip(fs, vals))); k = rnd.randrange(len(f[3]))
    return msgs + [{"role": "user", "content": f[3][k]}, {"role": "assistant", "content": fill(f[4][k], v, rnd)}]


def pro(rnd, n):
    out = []
    M = rows(f"{H}/datasets--openlifescienceai--medmcqa/snapshots/*/data/train-*.parquet"); rnd.shuffle(M)
    for r in M:
        if len(out) >= n["medmcqa"]: break
        exp = (r.get("exp") or "").strip(); opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
        if r.get("choice_type") != "single" or not (80 < len(exp) < 900) or "Ans" in exp[:6] or r["cop"] not in (0, 1, 2, 3): continue
        if re.search(r"(?i)all of the above|none of the above|both|except", r["question"] + " ".join(opts)): continue
        exp = re.sub(r"(?i)^(ans(wer)?[\s.:-]*[a-d]?[\s.:-]*)", "", exp).strip(); exp = re.sub(r"\s+", " ", exp)
        a = opts[r["cop"]].strip(); a = a[0].upper() + a[1:]
        out.append(("pro_medmcqa", [{"role": "user", "content": r["question"].strip()}, {"role": "assistant", "content": f"{a}. {exp}"}]))
    SQ = rows(f"{H}/datasets--derek-thomas--ScienceQA/snapshots/*/data/train-*.parquet"); rnd.shuffle(SQ); k = 0
    for r in SQ:
        if k >= n["scienceqa"]: break
        if r.get("image") or not r.get("solution") or len(r["solution"]) > 700: continue
        a = r["choices"][r["answer"]]; q = r["question"] + ("" if "?" not in r["question"] or len(r["choices"]) > 4 else "")
        ctx = (r.get("hint") or "").strip()
        out.append(("pro_scienceqa", [{"role": "user", "content": (ctx + "\n\n" if ctx else "") + q + "\nOptions: " + "; ".join(r["choices"])},
                                      {"role": "assistant", "content": f"{a[0].upper() + a[1:]}. {r['solution'].strip()}"}])); k += 1
    return out


def main():
    N_TR = dict(squad=5000, hotpot=3000, pubmed=3000, sciq=2500)
    tr, rnd = build("train", 1, N_TR)
    pairs = short_pairs()
    tr += [("mem_conv", mem_conv(rnd, pairs)[0]) for _ in range(4000)]
    tr += [("mem_tool", mem_tool(rnd)) for _ in range(1500)] + [("mem_profile", mem_profile(rnd, pairs)) for _ in range(2000)]
    tr += pro(rnd, dict(medmcqa=4000, scienceqa=1500))
    with open(OUT, "w") as f:
        for k, m in tr: f.write(json.dumps(dict(kind=k, messages=m), ensure_ascii=False) + "\n")
    # held-out: validation splits for RAG, another seed for memory
    he, rnd2 = build("validation", 99, dict(squad=200, hotpot=150, pubmed=0, sciq=150))
    rnd2.seed(4242); mh = []
    for _ in range(150):
        m, facts = mem_conv(rnd2, pairs); mh.append(("mem_conv", m, facts))
    held = [dict(kind=k, messages=m) for k, m in he] + [dict(kind=k, messages=m, facts=fs) for k, m, fs in mh]
    json.dump(held, open(HELD, "w"), ensure_ascii=False)
    from collections import Counter
    print("TRAIN", dict(Counter(k for k, _ in tr)), "| HELDOUT", dict(Counter(h["kind"] for h in held)), flush=True)


if __name__ == "__main__":
    main()
