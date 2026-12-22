#!/usr/bin/env python3
"""Verified instruction-following data (single-turn + multi-turn constraint stacking), bilingual.

  build    -> requests (base request from the train pool + IFEval-registry constraints, zh constraints written in Chinese)
  assemble -> keep only turns whose answer passes the official IFEval checker for ALL constraints given so far
Prompts are new compositions (train-pool requests); ev2 13-gram decontamination is applied again at pack time.
"""
import argparse, json, random, re, sys
import pandas as pd

sys.path.insert(0, "/opt/epode_ev2/code/ev2")
D = "/opt/epode_data2"
SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
CJK = re.compile(r"[一-鿿]")

EN_IDS = ["keywords:existence", "keywords:frequency", "keywords:forbidden_words", "keywords:letter_frequency",
          "length_constraints:number_sentences", "length_constraints:number_paragraphs", "length_constraints:number_words",
          "length_constraints:nth_paragraph_first_word", "detectable_content:number_placeholders", "detectable_content:postscript",
          "detectable_format:number_bullet_lists", "detectable_format:constrained_response", "detectable_format:number_highlighted_sections",
          "detectable_format:multiple_sections", "detectable_format:json_format", "detectable_format:title", "combination:two_responses",
          "combination:repeat_prompt", "startend:end_checker", "change_case:capital_word_frequency", "change_case:english_capital",
          "change_case:english_lowercase", "punctuation:no_comma", "startend:quotation"]
ZH_IDS = ["keywords:existence", "keywords:forbidden_words", "keywords:frequency", "length_constraints:number_paragraphs",
          "detectable_content:postscript", "detectable_content:number_placeholders", "detectable_format:number_bullet_lists",
          "detectable_format:title", "detectable_format:json_format", "detectable_format:number_highlighted_sections",
          "detectable_format:multiple_sections", "combination:repeat_prompt", "startend:end_checker", "startend:quotation",
          "punctuation:no_comma"]
ZH_END = ["还有什么可以帮你的吗？", "希望对你有帮助。", "以上就是我的建议。", "祝你一切顺利！", "如有疑问，欢迎继续提问。"]
ZH_WORDS = ["时间", "方法", "建议", "重要", "简单", "经验", "问题", "计划", "注意", "效果", "朋友", "生活", "学习", "工作", "健康"]
NO_MIX = {"combination:repeat_prompt", "detectable_format:json_format", "combination:two_responses", "startend:quotation",
          "detectable_format:constrained_response"}  # keep these as the only "structural" constraint of a conversation

SYS = {"en": ("You are a helpful assistant. Follow every constraint in the user's messages exactly, including all constraints from "
              "earlier turns: each reply must be a complete, natural answer to the original request that satisfies every constraint "
              "given so far. Never mention the constraints themselves."),
       "zh": ("你是一个有帮助的助手。严格遵守用户提出的每一条约束，包括之前轮次提出的所有约束：每次回复都必须是对最初请求的完整、自然的回答，"
              "并同时满足迄今为止的全部约束。不要在回答中提及这些约束本身。")}


def zh_desc(iid, kw):
    rel = lambda r: "至少" if r == "at least" else "少于"
    if iid == "keywords:existence": return f"回答中必须包含以下关键词：{'、'.join(kw['keywords'])}。"
    if iid == "keywords:forbidden_words": return f"回答中不能出现以下词语：{'、'.join(kw['forbidden_words'])}。"
    if iid == "keywords:frequency": return f"词语“{kw['keyword']}”在回答中{rel(kw['relation'])}出现{kw['frequency']}次。"
    if iid == "length_constraints:number_paragraphs": return f"回答必须恰好包含{kw['num_paragraphs']}个段落，段落之间用 markdown 分隔线 *** 隔开。"
    if iid == "detectable_content:postscript": return f"在回答的末尾加上一段以 {kw['postscript_marker']} 开头的附言。"
    if iid == "detectable_content:number_placeholders": return f"回答中至少包含{kw['num_placeholders']}个用方括号表示的占位符，例如[地址]。"
    if iid == "detectable_format:number_bullet_lists": return f"回答必须恰好包含{kw['num_bullets']}个要点，使用 markdown 要点格式，例如：\n* 这是第一点\n* 这是第二点"
    if iid == "detectable_format:title": return "回答必须包含一个标题，用双角括号括起来，例如<<喜悦之诗>>。"
    if iid == "detectable_format:json_format": return "整个回答必须是 JSON 格式，可以用 markdown 代码块包裹。"
    if iid == "detectable_format:number_highlighted_sections": return f"用 markdown 至少突出显示{kw['num_highlights']}个部分，例如 *突出的部分*。"
    if iid == "detectable_format:multiple_sections": return f"回答必须分成{kw['num_sections']}个部分，每个部分以“{kw['section_spliter']} X”开头标注，例如：{kw['section_spliter']} 1"
    if iid == "combination:repeat_prompt": return "先一字不差地复述下面这个请求，然后再给出回答（复述之前不要说任何话；需要复述的请求不包括这句话）。"
    if iid == "startend:end_checker": return f"回答必须以这句话结尾：“{kw['end_phrase']}”，后面不能再有任何内容。"
    if iid == "startend:quotation": return "整个回答要用英文双引号 \" 括起来。"
    if iid == "punctuation:no_comma": return "回答中不要使用任何逗号。"
    raise KeyError(iid)


def make_constraint(iid, lang, base, rng):
    from lm_eval.tasks.ifeval import instructions_registry as R
    inst = R.INSTRUCTION_DICT[iid](iid)
    over = {}
    if iid == "combination:repeat_prompt":
        over["prompt_to_repeat"] = base
    words = re.findall(r"[A-Za-z]{5,}", base) if lang == "en" else [w for w in ZH_WORDS]
    if iid == "keywords:existence" and words:
        over["keywords"] = rng.sample(sorted(set(w.lower() for w in words)) if lang == "en" else words, k=min(2, len(set(words))))
    if lang == "zh":
        if iid == "keywords:forbidden_words": over["forbidden_words"] = rng.sample(ZH_WORDS, 2)
        if iid == "keywords:frequency": over.update(keyword=rng.choice(ZH_WORDS), frequency=rng.randint(1, 3), relation="at least")
        if iid == "startend:end_checker": over["end_phrase"] = rng.choice(ZH_END)
    desc = inst.build_description(**over)
    kw = inst.get_instruction_args() or {}
    if lang == "zh":
        desc = zh_desc(iid, kw)
    return dict(id=iid, kwargs=kw, text=desc)


def pick_ids(lang, n, rng):
    from lm_eval.tasks.ifeval import instructions_registry as R
    pool = EN_IDS if lang == "en" else ZH_IDS
    out = []
    tries = 0
    while len(out) < n and tries < 200:
        tries += 1
        c = rng.choice(pool)
        if c in out or any(c in R.INSTRUCTION_CONFLICTS.get(o, set()) or o in R.INSTRUCTION_CONFLICTS.get(c, set()) for o in out):
            continue
        if c in NO_MIX and any(o in NO_MIX for o in out):
            continue
        out.append(c)
    return out


def base_prompts(n, seed):
    f = pd.read_parquet(f"{D}/features.parquet")
    t = pd.read_parquet(f"{D}/tags.parquet")
    df = f.merge(t, on="off")
    df = df[df.c.isin(["chat", "knowledge", "reading", "instruction"]) & (df.q >= 4) & (df.d <= 2) & (df.n_asst == 1) & (df.sys == 0)
            & (df.u0_chars.between(15, 600)) & (df.rep == 0)]
    df = df[(df.lang == "zh") | (df.cjk < 0.01)]
    zh = df[df.lang == "zh"].sample(n=min(int(n * .45), (df.lang == "zh").sum()), random_state=seed)
    en = df[df.lang != "zh"].sample(n=n - len(zh), random_state=seed)
    out = []
    with open(SRC, "rb") as fh:
        for r in pd.concat([zh, en]).itertuples():
            fh.seek(r.off)
            d = json.loads(fh.readline())
            u = d["messages"][0]["content"]
            if re.search(r"(words|sentences|paragraph|bullet|JSON|字以内|段落|要点)", u):
                continue  # avoid requests that already carry their own (possibly conflicting) format constraints
            out.append(("zh" if r.lang == "zh" else "en", u, r.off))
    rng = random.Random(seed); rng.shuffle(out)
    return out


def build(n_single, n_multi, seed):
    rng = random.Random(seed)
    bases = base_prompts(int((n_single + n_multi) * 1.15), seed)
    reqs = []
    for i, (lang, u, off) in enumerate(bases[:n_single + n_multi]):
        multi = i >= n_single
        k = rng.choice([1, 1, 2, 2, 3]) if not multi else 3
        ids = pick_ids(lang, k, rng)
        if multi and len(ids) < 3:
            ids = pick_ids(lang, 3, random.Random(rng.random()))
            if len(ids) < 3:
                continue
        cons = [make_constraint(c, lang, u, rng) for c in ids]
        if not multi:
            turns = [u + ("\n\n" if rng.random() < .5 else " ") + " ".join(c["text"] for c in cons)]
            groups = [cons]
        else:  # Multi-IF style: first turn request + constraint 1, then one new constraint per turn, all accumulate
            turns = [u + "\n\n" + cons[0]["text"], cons[1]["text"], cons[2]["text"]]
            groups = [cons[:1], cons[:2], cons[:3]]
        reqs.append(dict(id=f"if{i:06d}_{off}", lang=lang, base=u, system=SYS[lang], user_turns=turns, max_new=1200,
                         checks=[[dict(id=c["id"], kwargs=c["kwargs"]) for c in g] for g in groups]))
    with open(f"{D}/ifgen.req.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("requests", len(reqs))


def assemble():
    from tasks import score_ifeval_like, rep_abnormal
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/ifgen.req.jsonl")}
    kept, stats = [], {"single_pass": 0, "single": 0, "multi_turns_kept": [0, 0, 0, 0]}
    out = open(f"{D}/ifgen_verified.jsonl", "w")
    for l in open(f"{D}/ifgen.out.jsonl"):
        o = json.loads(l); q = reqs[o["id"]]
        msgs = []
        ok_turns = 0
        for t, (u, a, fin, g) in enumerate(zip(q["user_turns"], o["outputs"], o["finish"], q["checks"])):
            if fin != "stop" or not a.strip() or rep_abnormal(a) or "<think>" in a:
                break
            doc = dict(key=0, prompt=q["user_turns"][0], instruction_id_list=[c["id"] for c in g], kwargs=[c["kwargs"] for c in g])
            try:
                if not score_ifeval_like(doc, a)["prompt_level_strict_acc"]:
                    break
            except Exception:
                break
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            ok_turns += 1
        if len(q["user_turns"]) == 1:
            stats["single"] += 1; stats["single_pass"] += ok_turns
        else:
            stats["multi_turns_kept"][ok_turns] += 1
        if ok_turns:
            out.write(json.dumps(dict(id="ifv_" + o["id"], source="teacher_ifverified_v1", category="instruction", language=q["lang"],
                                      messages=msgs), ensure_ascii=False) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "assemble"])
    ap.add_argument("--single", type=int, default=50000)
    ap.add_argument("--multi", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()
    build(a.single, a.multi, a.seed) if a.mode == "build" else assemble()
