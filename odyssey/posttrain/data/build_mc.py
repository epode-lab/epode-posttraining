#!/usr/bin/env python3
"""build_mc.py OUT_DIR: multiple-choice and reading rows from benchmark TRAIN splits, with short direct answers, for the SFT mix.

Why: after SFT on the teacher set (no multiple-choice rows) the model started to write a paragraph of reasoning before choosing, and zero-shot
MMLU fell from 42.3 to 33.3 (LogiQA 28.1 to 23.7). These rows teach: a multiple-choice question gets the answer first, in one clear form.
Sources (train splits only; every row is checked against the benchmark index of posttrain_v1/code/decontam.py and dropped on any hit):
  MMLU auxiliary_train, ARC-Easy / ARC-Challenge, OpenBookQA, SciQ, CommonsenseQA, QASC, LogiQA, RACE (English); CLUE C3, C-Eval dev and CMMLU dev
  (the 5-per-subject few-shot splits) (Chinese).
Options are reshuffled so that the correct letter is uniform. Prompt and answer styles vary (the first is the layout of our fast evaluation):
  question + "Answer choices:" + "(A) ..."               -> "The answer is (C)."  or  "The answer is (C) <option text>."
  question + "A. ..." + an instruction to give the letter -> "C"
  the same in Chinese                                     -> "C"  or  "答案是 (C)。"
Rows: {"ids", "mask", "src": "mc_<set>", "id", "lang"}; 1 in 200 goes to dev.jsonl; MANIFEST.json has the counts."""
import collections, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/opt/posttrain_v1/code")
from datasets import load_dataset, get_dataset_config_names
from ody_chat import OdyRenderer
from decontam import Index
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); R = OdyRenderer(); IDX = Index.load("/data/posttrain_b300_backup/data/decontam/index_v1e.pkl")
L = "ABCDEFGHIJ"; st = collections.Counter()
EN_LETTER = ["Answer with the letter of the correct option only.", "Reply with just the letter.", "Which option is correct? Give only the letter.", "Respond with a single letter."]
ZH_LETTER = ["请直接回答正确选项的字母。", "只回答选项字母。", "请选出正确答案，只写字母。"]


def items():
    """(set, id, question, options, gold index, lang, cap)"""
    def take(name, it, cap):
        rows = list(it); random.Random(name).shuffle(rows)
        for k, (q, opts, g, lang) in enumerate(rows[:cap]): yield name, f"{name}-{k}", q, opts, g, lang
    def safe(name, fn, cap):
        try: yield from take(name, fn(), cap)
        except Exception as e: print(name, "FAILED", repr(e)[:200], flush=True)
    def mmlu():
        for r in load_dataset("cais/mmlu", "auxiliary_train", split="train"):
            r = r.get("train", r)
            if len(r["question"]) <= 1200: yield r["question"], list(r["choices"]), int(r["answer"]), "en"
    def arc(cfg):
        def f():
            for r in load_dataset("allenai/ai2_arc", cfg, split="train"):
                if r["answerKey"] in r["choices"]["label"]: yield r["question"], list(r["choices"]["text"]), r["choices"]["label"].index(r["answerKey"]), "en"
        return f
    def obqa():
        for r in load_dataset("allenai/openbookqa", "main", split="train"): yield r["question_stem"], list(r["choices"]["text"]), r["choices"]["label"].index(r["answerKey"]), "en"
    def sciq():
        for r in load_dataset("allenai/sciq", split="train"): yield r["question"], [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]], 0, "en"
    def csqa():
        for r in load_dataset("tau/commonsense_qa", split="train"):
            if r["answerKey"] in r["choices"]["label"]: yield r["question"], list(r["choices"]["text"]), r["choices"]["label"].index(r["answerKey"]), "en"
    def qasc():
        for r in load_dataset("allenai/qasc", split="train"): yield r["question"], list(r["choices"]["text"]), r["choices"]["label"].index(r["answerKey"]), "en"
    def logiqa():
        for r in load_dataset("EleutherAI/logiqa", split="train"): yield r["context"].strip() + "\n\n" + r["question"].strip(), [o.strip() for o in r["options"]], "abcd".index(str(r["label"]).strip().lower()), "en"
    def race():
        for r in load_dataset("ehovy/race", "all", split="train"):
            if len(r["article"]) <= 2500: yield r["article"].strip() + "\n\n" + r["question"].strip(), list(r["options"]), "ABCD".index(r["answer"]), "en"
    def c3():
        for r in load_dataset("clue/clue", "c3", split="train"):
            if r["answer"] in r["choice"] and len("".join(r["context"])) <= 1500: yield "\n".join(r["context"]) + "\n\n" + r["question"], list(r["choice"]), r["choice"].index(r["answer"]), "zh"
    def zh_dev(repo, key_q):
        def f():
            for c in get_dataset_config_names(repo):
                try:
                    for r in load_dataset(repo, c, split="dev"): yield str(r[key_q]).strip(), [str(r[x]) for x in "ABCD"], "ABCD".index(str(r.get("answer", r.get("Answer"))).strip()), "zh"
                except Exception: pass
        return f
    sets = [("mmlu_aux", mmlu, 20000), ("arc_easy", arc("ARC-Easy"), 3000), ("arc_challenge", arc("ARC-Challenge"), 2000), ("openbookqa", obqa, 5000), ("sciq", sciq, 6000),
            ("commonsenseqa", csqa, 6000), ("qasc", qasc, 4000), ("logiqa", logiqa, 8000), ("race", race, 4000), ("c3", c3, 6000),
            ("ceval_dev", zh_dev("ceval/ceval-exam", "question"), 400), ("cmmlu_dev", zh_dev("haonan-li/cmmlu", "Question"), 400)]
    only = set(filter(None, os.environ.get("MC_ONLY", "").split(",")))      # MC_ONLY=logiqa: only these sets (e.g. from an offline cache)
    for name, fn, cap in sets:
        if not only or name in only: yield from safe(name, fn, cap)


rows = collections.Counter(); toks = collections.Counter(); letters = collections.Counter()
with open(f"{OUT}/train.jsonl", "w") as ft, open(f"{OUT}/dev.jsonl", "w") as fd:
    for name, rid, q, opts, g, lang in items():
        opts = [str(o).strip() for o in opts]
        if not q or len(opts) < 2 or len(opts) > 8 or any(not o for o in opts): st["drop_shape"] += 1; continue
        if IDX.hits(q + "\n" + "\n".join(opts)) > 0: st["drop_benchmark_overlap"] += 1; st[f"overlap_{name}"] += 1; continue
        rng = random.Random(rid); order = list(range(len(opts))); rng.shuffle(order); opts = [opts[i] for i in order]; g = order.index(g); style = rng.random()
        if lang == "en":
            if style < 0.55:
                user = q.strip() + "\n\nAnswer choices:\n" + "\n".join(f"({L[i]}) {o}" for i, o in enumerate(opts))
                reply = f"The answer is ({L[g]})." if rng.random() < 0.5 else f"The answer is ({L[g]}) {opts[g].rstrip('.')}."
            elif style < 0.85:
                user = q.strip() + "\n\n" + "\n".join(f"{L[i]}. {o}" for i, o in enumerate(opts)) + "\n\n" + rng.choice(EN_LETTER); reply = L[g]
            else:
                user = "Question: " + q.strip() + "\nOptions:\n" + "\n".join(f"{L[i]}) {o}" for i, o in enumerate(opts)); reply = f"The answer is ({L[g]}) {opts[g].rstrip('.')}."
        else:
            if style < 0.6:
                user = q.strip() + "\n\n" + "\n".join(f"{L[i]}. {o}" for i, o in enumerate(opts)) + "\n\n" + rng.choice(ZH_LETTER); reply = L[g]
            else:
                user = q.strip() + "\n\n选项：\n" + "\n".join(f"({L[i]}) {o}" for i, o in enumerate(opts)); reply = f"答案是 ({L[g]})。"
        ids, mask = R.render([{"role": "user", "content": user}, {"role": "assistant", "content": reply}])
        if len(ids) > 2048: st["drop_long"] += 1; continue
        row = dict(ids=ids, mask=mask, src="mc_" + name, id=rid, lang=lang)
        dev = int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16) % 200 == 0
        (fd if dev else ft).write(json.dumps(row) + "\n"); rows[row["src"] + (":dev" if dev else "")] += 1; toks[row["src"]] += len(ids); letters[L[g]] += 1
json.dump(dict(rows=dict(rows), tokens=dict(toks), dropped=dict(st), gold_letters=dict(letters)), open(f"{OUT}/MANIFEST.json", "w"), indent=1)
print("MC_DONE", json.dumps(dict(rows=sum(v for k, v in rows.items() if not k.endswith(":dev")), tokens=sum(toks.values()), dropped=dict(st), gold_letters=dict(letters))))
