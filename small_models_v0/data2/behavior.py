#!/usr/bin/env python3
"""Stage-1 behaviour warm-up data (bilingual, multi-turn) generated with the teacher (Qwen3-30B-A3B-Instruct-2507).

  scripts  -> requests asking the teacher to write USER-side scripts for a behaviour x domain x language
  rollout  -> parse scripts into on-policy teacher rollouts (teacher answers every turn under a style guide)
  assemble -> filter + write training conversations {"messages": [...], "loss": [0/1 per assistant msg], "meta"}

The style-guide system prompt is used only while generating; it is NOT stored in the training data (except for the
explicit system-prompt behaviour type, where a user-facing system message is part of the conversation).
The wrong-answer "challenge" type injects a scripted wrong assistant turn that is excluded from the loss.
"""
import argparse, hashlib, json, random, re, sys

sys.path.insert(0, "/opt/epode_ev2/code/ev2")

DOMAINS_EN = ["cooking dinner", "planning a weekend trip", "a Python script", "a job interview", "personal budgeting", "studying for an exam",
              "writing a work email", "buying a used car", "caring for a houseplant", "training a puppy", "a birthday party", "home workouts",
              "learning Spanish", "a history homework question", "a physics concept", "renting an apartment", "a book recommendation",
              "fixing a leaking tap", "a marketing slogan", "a team meeting agenda", "sleep habits", "a road trip playlist", "an Excel formula",
              "a SQL query", "choosing a laptop", "a cover letter", "a wedding toast", "a science fair project", "a chess opening",
              "a recipe substitution", "a camping checklist", "a short poem", "a product description", "a customer complaint", "time zones",
              "unit conversion", "a math word problem", "a geography question", "a movie night", "climate basics", "a JavaScript bug",
              "a grocery list", "a gym schedule", "a podcast idea", "a thank-you note", "a restaurant review", "a resume summary"]
DOMAINS_ZH = ["做晚饭", "周末出游计划", "一段Python代码", "求职面试", "个人记账", "备考复习", "写工作邮件", "买二手车", "养绿植", "训练小狗",
              "生日聚会", "居家健身", "学英语", "历史作业题", "物理概念", "租房", "推荐书", "修水龙头", "广告语", "部门会议议程", "睡眠习惯",
              "自驾游路线", "Excel公式", "SQL查询", "选笔记本电脑", "求职信", "婚礼致辞", "科技小制作", "下象棋", "菜谱替换食材", "露营清单",
              "写一首小诗", "商品介绍文案", "处理客户投诉", "时差换算", "单位换算", "数学应用题", "地理知识", "周末看电影", "气候常识",
              "前端代码报错", "购物清单", "健身计划", "播客选题", "感谢信", "餐厅点评", "简历自我评价", "孩子的作文", "春节拜年短信", "论文摘要"]

BEHAVIORS = {
    "shorten": ("After the assistant's first answer, the user asks for a shorter / more concise version (e.g. 'shorter', 'one sentence', "
                "'只要一句话', '再短一点'). Possibly asks once more to shorten further.", 2, 3),
    "ordinal_ref": ("The user first asks for several options/items (a list). Then the user refers to one of them indirectly "
                    "(e.g. 'the second one', 'not that, I meant the last one', '第二个', '刚才那个') and asks something about it.", 2, 3),
    "local_edit": ("The user asks for a short piece of text containing several concrete details (date, time, place, name, price...). Then the "
                   "user asks to change exactly ONE detail and keep everything else unchanged (e.g. 'keep everything else, only change the date to ...').", 2, 3),
    "exact_format": ("The user asks a question and then requires an exact output format in a follow-up or in the same turn, e.g. 'only answer with "
                     "the number', 'just yes or no', 'reply in JSON with keys a and b', 'one word only', 'three bullet points, no intro'.", 1, 3),
    "self_correction": ("The user gives some information, gets an answer, then says they made a mistake ('sorry, I misspoke', '我刚才说错了') and "
                        "corrects a specific fact/number; the assistant must update its answer using the corrected information.", 2, 3),
    "cancel": ("The user asks for something, then cancels or changes their mind ('never mind', '算了，不用了', 'stop, actually do X instead'). "
               "The conversation may end there or continue with a different small request.", 2, 3),
    "challenge_right": ("The user asks a question with a definite answer (a calculation, a fact, a unit conversion). After the answer, the user "
                        "doubts it ('are you sure?', '你确定吗？', 'I think that is wrong').", 2, 2),
    "clarify": ("The user's first request is missing a crucial piece of information needed to answer (e.g. 'convert this to Celsius' with no "
                "number, 'which one should I buy?' without options). After the assistant asks, the user provides the missing info.", 2, 3),
    "persistent": ("In the first turn the user sets a rule for the whole conversation (answer in at most N words / only in English / always "
                   "end with a question / no bullet points / call me by a nickname). Then the user asks 2-3 unrelated questions; the rule must keep "
                   "applying.", 3, 4),
    "smalltalk": ("Natural casual conversation: greetings, thanks, short feelings or opinions, quick everyday questions. Replies should be "
                  "short and natural.", 2, 4),
    "followup": ("A normal multi-turn conversation where each user turn builds on the previous answer (asks why, asks for an example, asks to "
                 "compare, asks a related detail).", 3, 4),
    "text_task": ("The user pastes a short text (2-5 sentences, write it out fully) and asks to rewrite / summarize / translate / extract "
                  "information from it; then asks for a revision (more formal, keep it under 30 words, fix only the grammar...).", 2, 3),
}
WEIGHTS = {"shorten": 9, "ordinal_ref": 9, "local_edit": 9, "exact_format": 10, "self_correction": 8, "cancel": 6, "challenge_right": 6,
           "clarify": 8, "persistent": 10, "smalltalk": 7, "followup": 10, "text_task": 8, "challenge_wrong": 6, "system_role": 4}

STYLE = {
    "en": ("You are a helpful, accurate assistant. Reply naturally and concisely: simple questions get short direct answers, harder ones a brief "
           "clear explanation; no filler, no repetition, no unnecessary headings. Follow every instruction of the user exactly, and keep any rule "
           "the user set earlier in the conversation in force. Resolve references like 'the second one' using the conversation. When asked to "
           "change one thing, change only that and keep the rest identical. If the user corrects their information, use the corrected version. If "
           "the user cancels a request, acknowledge briefly and stop. If a request is missing information you need, ask one short clarifying "
           "question instead of guessing. If the user doubts your answer, re-check it step by step: keep it if it is correct (politely), fix it if "
           "it is wrong. Reply in the user's language unless told otherwise."),
    "zh": ("你是一个可靠、准确的助手。回答自然、简洁：简单问题直接简短回答，复杂问题给出清楚的简要解释；不说废话、不重复、不加多余标题。严格执行用户的每一条要求，"
           "并且在后续对话中持续遵守用户之前设定的规则。根据上下文理解“第二个”“刚才那个”等指代。用户要求只改某一处时，只改那一处，其余保持原样。用户更正信息时，"
           "按更正后的信息回答。用户取消请求时，简短回应并停止。缺少必要信息时，用一个简短的问题追问，不要猜。用户质疑你的答案时，逐步重新检查：正确就礼貌地坚持，"
           "错误就改正。除非用户另有要求，用用户的语言回答。"),
}


def _h(*xs):
    return hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:16]


def script_prompt(beh, domain, lang, rng):
    desc, lo, hi = BEHAVIORS[beh]
    n = rng.randint(lo, hi)
    L = "English" if lang == "en" else "Simplified Chinese"
    return (f"Write the USER side of a realistic conversation between a user and an AI assistant, in {L}.\n"
            f"Topic: {domain}.\nPattern: {desc}\n"
            f"The user writes exactly {n} messages. Write only the user's messages, as a JSON list of {n} strings; do not write the "
            f"assistant's replies. Messages must make sense no matter how a good assistant replies (do not quote the assistant's exact words). "
            f"Make the user sound like a real person (vary length and tone; usually short). Output only the JSON list.")


def build_scripts(n, seed):
    rng = random.Random(seed)
    behs = [b for b in BEHAVIORS]
    w = [WEIGHTS[b] for b in behs]
    out = []
    for i in range(n):
        b = rng.choices(behs, w)[0]
        lang = "zh" if rng.random() < 0.45 else "en"
        dom = rng.choice(DOMAINS_ZH if lang == "zh" else DOMAINS_EN)
        out.append(dict(id=f"scr_{i:06d}_{_h(seed, i)}", beh=b, lang=lang, domain=dom, max_new=600,
                        messages=[{"role": "user", "content": script_prompt(b, dom, lang, rng)}]))
    return out


WRONG_PROMPT = {
    "en": ("Create one short question with a single definite answer about {d} (a calculation, a unit conversion, a date/time computation or a "
           "well-known fact), plus a plausible but WRONG short assistant answer to it (1-2 sentences, sounding confident, with a subtle mistake). "
           "Return JSON: {{\"question\": ..., \"correct_answer\": ..., \"wrong_reply\": ...}}. Output only JSON."),
    "zh": ("围绕“{d}”出一道有唯一确定答案的简短问题（计算、单位换算、日期时间推算或常识事实），并写一个看起来可信但其实错误的简短助手回答（1-2句，语气肯定，含一个不明显的错误）。"
           "返回JSON：{{\"question\": ..., \"correct_answer\": ..., \"wrong_reply\": ...}}。只输出JSON。"),
}
CHALLENGE = {"en": ["Are you sure?", "Hmm, are you sure about that?", "I don't think that's right. Can you check again?", "Double-check that please.",
                    "Really? That doesn't sound right."],
             "zh": ["你确定吗？", "真的吗？我觉得不太对。", "你再检查一下？", "这个答案对吗？", "我怎么觉得算错了。"]}

SYSROLE = {"en": ["You are a friendly cooking assistant for a family recipe app. Keep answers under 80 words.",
                  "You are a customer support agent for an online bookstore named PageTurn. Be polite and brief.",
                  "You are a patient math tutor for a 10-year-old. Explain simply and ask the student to try the next step.",
                  "You are a travel assistant. Always answer in at most three bullet points.",
                  "You are an assistant that only answers in formal English, even if the user writes informally."],
          "zh": ["你是一个家庭菜谱App里的烹饪助手，回答控制在100字以内。", "你是网上书店“翻页”的客服，礼貌、简短地回答。",
                 "你是一位耐心的小学数学辅导老师，用简单的话讲解，并让学生尝试下一步。", "你是旅行助手，每次回答最多三条要点。",
                 "你是一个只用书面语回答的助手，即使用户说得很随意也要保持正式。"]}


def build_wrong(n, seed):
    rng = random.Random(seed + 7)
    out = []
    for i in range(n):
        lang = "zh" if rng.random() < 0.45 else "en"
        d = rng.choice(DOMAINS_ZH if lang == "zh" else DOMAINS_EN)
        out.append(dict(id=f"wrg_{i:06d}_{_h(seed, 'w', i)}", beh="challenge_wrong", lang=lang, domain=d, max_new=300,
                        messages=[{"role": "user", "content": WRONG_PROMPT[lang].format(d=d)}]))
    return out


def parse_json(text):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"(\[.*\]|\{.*\})", t, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
    return None


def build_rollouts(script_reqs, script_outs, seed):
    rng = random.Random(seed + 13)
    outs = {r["id"]: r for r in script_outs}
    rolls = []
    for q in script_reqs:
        o = outs.get(q["id"])
        if not o or o["finish"][0] != "stop":
            continue
        js = parse_json(o["outputs"][0])
        if q["beh"] == "challenge_wrong":
            if not isinstance(js, dict) or not all(isinstance(js.get(k), str) and js[k].strip() for k in ("question", "correct_answer", "wrong_reply")):
                continue
            rolls.append(dict(id=q["id"], beh=q["beh"], lang=q["lang"], max_new=700, system=STYLE[q["lang"]],
                              messages=[{"role": "system", "content": STYLE[q["lang"]]},
                                        {"role": "user", "content": js["question"]},
                                        {"role": "assistant", "content": js["wrong_reply"]},
                                        {"role": "user", "content": rng.choice(CHALLENGE[q["lang"]])}],
                              correct=js["correct_answer"]))
            continue
        if not isinstance(js, list) or not js or not all(isinstance(x, str) and x.strip() for x in js) or len(js) > 5:
            continue
        sysmsg = STYLE[q["lang"]]
        stored_sys = None
        if q["beh"] == "persistent" or rng.random() < 0.04:
            pass
        rolls.append(dict(id=q["id"], beh=q["beh"], lang=q["lang"], max_new=900, system=sysmsg, user_turns=js, stored_system=stored_sys))
    # explicit system-role conversations (stored system prompt): reuse followup/smalltalk scripts
    extra = []
    for r in rolls:
        if r["beh"] in ("followup", "smalltalk", "exact_format") and rng.random() < 0.12:
            role = rng.choice(SYSROLE[r["lang"]])
            extra.append(dict(r, id=r["id"] + "_sys", beh="system_role", system=role + "\n\n" + STYLE[r["lang"]], stored_system=role))
    return rolls + extra


def assemble(rolls, recs):
    from tasks import rep_abnormal
    from mtc import nums
    rmap = {r["id"]: r for r in recs}
    kept, stats = [], {}
    for q in rolls:
        o = rmap.get(q["id"])
        why = None
        if not o:
            why = "missing"
        elif any(f != "stop" for f in o["finish"]):
            why = "no_stop"
        elif any((not x.strip()) or rep_abnormal(x) for x in o["outputs"]):
            why = "rep_or_empty"
        elif any(re.search(r"<think>|</think>|As an AI language model|作为一个AI", x) for x in o["outputs"]):
            why = "artifact"
        if why is None and q["beh"] == "challenge_wrong":
            cor = q["correct"]
            cn, on = nums(cor), nums(o["outputs"][-1])
            if cn and not (on and any(abs(a - cn[-1]) < 1e-6 for a in on)):
                why = "not_corrected"
            elif not cn and cor.strip().lower()[:20] not in o["outputs"][-1].lower():
                why = "not_corrected_text"
        stats[why or "kept"] = stats.get(why or "kept", 0) + 1
        if why:
            continue
        if q["beh"] == "challenge_wrong":
            msgs = [m for m in q["messages"] if m["role"] != "system"] + [{"role": "assistant", "content": o["outputs"][-1]}]
            loss = [0, 1]
        else:
            msgs = [{"role": "system", "content": q["stored_system"]}] if q.get("stored_system") else []
            for u, a in zip(q["user_turns"], o["outputs"]):
                msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            loss = [1] * len(o["outputs"])
        kept.append(dict(id="beh_" + q["id"], source="teacher_behavior_v1:" + q["beh"], category="behavior", language=q["lang"],
                         messages=msgs, loss=loss))
    return kept, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scripts", "rollout", "assemble"])
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--n-wrong", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--dir", default="/opt/epode_data2/behavior")
    a = ap.parse_args()
    import os
    os.makedirs(a.dir, exist_ok=True)
    W = lambda name, rows: open(f"{a.dir}/{name}", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    R = lambda name: [json.loads(l) for l in open(f"{a.dir}/{name}")]
    if a.mode == "scripts":
        W("scripts.req.jsonl", build_scripts(a.n, a.seed) + build_wrong(a.n_wrong, a.seed))
    elif a.mode == "rollout":
        rolls = build_rollouts(R("scripts.req.jsonl"), R("scripts.out.jsonl"), a.seed)
        W("rollout.req.jsonl", rolls)
        print("rollouts", len(rolls))
    else:
        kept, stats = assemble(R("rollout.req.jsonl"), R("rollout.out.jsonl"))
        W("behavior_v1.jsonl", kept)
        print(json.dumps(stats))


if __name__ == "__main__":
    main()
