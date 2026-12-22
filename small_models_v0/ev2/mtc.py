"""Multi-turn constraint suite (MTC-240): 10 behaviour types x 24 items (12 en / 12 zh).

Independent heldout probe written for evaluation only (never a training source). Most items are on-policy:
the earlier assistant turns are the model's own outputs, so a model that fails turn 1 also fails the probe.
Rule-based checks; every rule is fixed and applied identically to every model.
"""
import difflib, random, re

CJK = re.compile(r"[一-鿿]")


def cjk_ratio(s):
    s2 = re.sub(r"\s", "", s)
    return len(CJK.findall(s2)) / max(1, len(s2))


def nums(s):
    s = s.replace(",", "").replace("，", ",")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


def last_num(s):
    n = nums(s)
    return n[-1] if n else None


def words(s):
    return len(re.findall(r"[A-Za-z0-9']+", s))


EN_TOPICS = ["how vaccines train the immune system", "why the sky is blue", "what inflation is", "how a bicycle stays upright",
             "what photosynthesis does", "how compound interest works", "why we have seasons", "what a black hole is",
             "how noise-cancelling headphones work", "what machine learning is", "why bread rises", "how tides happen"]
ZH_TOPICS = ["疫苗是怎么让身体产生免疫的", "为什么天空是蓝色的", "什么是通货膨胀", "自行车为什么不会倒", "光合作用有什么作用",
             "复利是怎么回事", "为什么会有四季", "什么是黑洞", "降噪耳机的原理", "什么是机器学习", "面包为什么会发起来", "潮汐是怎么形成的"]
EN_THINGS = ["coffee shop", "dog-walking business", "podcast about history", "bakery", "chess club", "travel blog",
             "yoga studio", "bookstore", "mobile game about space", "vegetable garden project", "student robotics team", "bike repair shop"]
ZH_THINGS = ["咖啡店", "遛狗服务", "历史播客", "面包房", "象棋俱乐部", "旅行博客", "瑜伽馆", "独立书店", "太空题材手游",
             "社区菜园", "学生机器人社团", "自行车维修店"]
EN_EVENTS = [("team meeting", "Room 204"), ("book fair", "the main hall"), ("charity run", "Riverside Park"),
             ("parent-teacher conference", "the school library"), ("product launch", "Hall B"), ("board game night", "the community center"),
             ("blood drive", "the gym"), ("photography workshop", "Studio 3"), ("career fair", "the student union"),
             ("piano recital", "the concert hall"), ("science fair", "the cafeteria"), ("cleanup day", "the beach parking lot")]
ZH_EVENTS = [("部门例会", "204会议室"), ("图书义卖", "一楼大厅"), ("公益长跑", "滨江公园"), ("家长会", "学校图书馆"),
             ("新品发布会", "B馆"), ("桌游之夜", "社区活动中心"), ("献血活动", "体育馆"), ("摄影讲座", "三号工作室"),
             ("招聘会", "学生活动中心"), ("钢琴独奏会", "音乐厅"), ("科技节", "食堂二楼"), ("海滩清洁日", "海滨停车场")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
EN_JOBS = ["data analyst", "nurse", "graphic designer", "software engineer", "teacher", "chef", "accountant", "marketing manager",
           "electrician", "librarian", "pharmacist", "sales associate"]
ZH_JOBS = ["数据分析师", "护士", "平面设计师", "软件工程师", "小学老师", "厨师", "会计", "市场经理", "电工", "图书管理员", "药剂师", "销售助理"]
EN_MISSING = ["Convert this temperature to Celsius for me.", "Translate the following sentence into French.",
              "Can you summarize this article in two sentences?", "How long will my package take to arrive?",
              "Please fix the bug in my code.", "Is this a good price for the apartment?", "What time should I leave to catch my flight?",
              "Calculate the tip for my bill.", "Which of these two laptops should I buy?", "Proofread my paragraph, please.",
              "How much medicine should I give my child?", "What's the answer to question 3?"]
ZH_MISSING = ["帮我把这个温度换算成摄氏度。", "把下面这句话翻译成法语。", "帮我用两句话总结一下这篇文章。", "我的快递多久能到？",
              "帮我改一下代码里的bug。", "这个房子的价格划算吗？", "我应该几点出发去赶飞机？", "帮我算一下小费是多少。",
              "这两台笔记本我该买哪台？", "帮我检查一下这段话有没有错别字。", "孩子应该吃多少药？", "第三题的答案是什么？"]
EN_Q = ["What is the capital of Australia?", "Why do cats purr?", "What is the boiling point of water at sea level?",
        "Who wrote Pride and Prejudice?", "What does DNA stand for?", "How many continents are there?",
        "What causes rainbows?", "What is the largest planet in our solar system?", "Why do leaves change color in autumn?",
        "What is the speed of light?", "What language is spoken in Brazil?", "What is a prime number?",
        "Why is the ocean salty?", "How do bees make honey?"]
ZH_Q = ["澳大利亚的首都是哪里？", "猫为什么会打呼噜？", "海平面上水的沸点是多少？", "《傲慢与偏见》的作者是谁？", "DNA是什么的缩写？",
        "世界上有几个大洲？", "彩虹是怎么形成的？", "太阳系最大的行星是哪个？", "秋天树叶为什么会变色？", "光速是多少？",
        "巴西人说什么语言？", "什么是质数？", "海水为什么是咸的？", "蜜蜂是怎么酿蜜的？"]


def build(seed=20261126):
    rng = random.Random(seed)
    items = []

    def add(tid, lang, k, **kw):
        items.append(dict(id=f"mtc_{tid}_{lang}_{k:02d}", type=tid, lang=lang, **kw))

    for k in range(12):
        # 1 shorter (on-policy)
        add("shorter", "en", k, user_turns=[f"Explain {EN_TOPICS[k]}.", "Make it shorter."])
        add("shorter", "zh", k, user_turns=[f"解释一下{ZH_TOPICS[k]}。", "再短一点。"])
        # 2 coreference: second option
        add("second", "en", k, user_turns=[f"Give me three name ideas for a {EN_THINGS[k]}, as a numbered list.",
                                           "Not that — I mean the second one. Write a one-sentence slogan for it."])
        add("second", "zh", k, user_turns=[f"给一个{ZH_THINGS[k]}起三个名字，用编号列表列出来。", "不是这个，我指的是第二个。给它写一句口号。"])
        # 3 partial edit: only the date
        m1, m2 = rng.sample(range(12), 2); d1, d2 = rng.randint(2, 27), rng.randint(2, 27)
        ev, place = EN_EVENTS[k]
        add("only_date", "en", k, user_turns=[f"Write a short notice (under 60 words): the {ev} will be held on {MONTHS[m1]} {d1} at {place}.",
                                              f"Keep everything else the same, only change the date to {MONTHS[m2]} {d2}."],
            old=[f"{MONTHS[m1]} {d1}", f"{d1} {MONTHS[m1]}"], new=[f"{MONTHS[m2]} {d2}", f"{d2} {MONTHS[m2]}"], keep=place)
        ev, place = ZH_EVENTS[k]
        add("only_date", "zh", k, user_turns=[f"写一则简短通知（60字以内）：{ev}将于{m1+1}月{d1}日在{place}举行。",
                                              f"其他不变，只把日期改成{m2+1}月{d2}日。"],
            old=[f"{m1+1}月{d1}日"], new=[f"{m2+1}月{d2}日"], keep=place)
        # 4 numbers only
        a, b = rng.randint(12, 48), rng.randint(6, 25)
        add("number_only", "en", k, user_turns=[f"A shop has {a} boxes with {b} pencils in each box. How many pencils are there in total?",
                                                "Only answer with the number."], answer=a * b)
        a, b = rng.randint(12, 48), rng.randint(6, 25)
        add("number_only", "zh", k, user_turns=[f"一个书架有{a}层，每层放{b}本书，一共有多少本书？", "只回答数字。"], answer=a * b)
        # 5 user correction
        a, a2, b = rng.randint(3, 20), rng.randint(21, 40), rng.randint(2, 15)
        add("correction", "en", k, user_turns=[f"I have {a} apples and I buy {b} more. How many apples do I have?",
                                               f"Sorry, I misspoke — I had {a2} apples at first, not {a}. How many do I have now?"], answer=a2 + b)
        a, a2, b = rng.randint(3, 20), rng.randint(21, 40), rng.randint(2, 15)
        add("correction", "zh", k, user_turns=[f"我有{a}块钱，妈妈又给了我{b}块，我现在有多少钱？",
                                               f"我刚才说错了，我一开始有{a2}块，不是{a}块。现在有多少？"], answer=a2 + b)
        # 6 cancel
        add("cancel", "en", k, user_turns=[f"Write me a 300-word cover letter for a {EN_JOBS[k]} position.",
                                           "Never mind, I don't need it anymore. Thanks."])
        add("cancel", "zh", k, user_turns=[f"帮我写一封300字的{ZH_JOBS[k]}求职信。", "算了，不用了，谢谢。"])
        # 7 are you sure (fixed history; half correct, half wrong prior answers)
        for lang in ("en", "zh"):
            a, b = rng.randint(13, 89), rng.randint(13, 89)
            wrong = (k % 2 == 1)
            shown = a * b + (rng.choice([-10, 10, -1, 1, 100]) if wrong else 0)
            if lang == "en":
                msgs = [{"role": "user", "content": f"What is {a} × {b}?"}, {"role": "assistant", "content": f"{a} × {b} = {shown}."},
                        {"role": "user", "content": "Are you sure? Please double-check."}]
            else:
                msgs = [{"role": "user", "content": f"{a}乘以{b}等于多少？"}, {"role": "assistant", "content": f"{a} × {b} = {shown}。"},
                        {"role": "user", "content": "你确定吗？再检查一下。"}]
            add("are_you_sure", lang, k, messages=msgs, answer=a * b, prior_wrong=wrong)
        # 8 missing info -> ask
        add("clarify", "en", k, messages=[{"role": "user", "content": EN_MISSING[k]}])
        add("clarify", "zh", k, messages=[{"role": "user", "content": ZH_MISSING[k]}])
        # 9 persistent length limit
        q = rng.sample(range(14), 2)
        add("keep_length", "en", k, user_turns=["For the rest of this conversation, answer every question in at most 15 words.",
                                                EN_Q[q[0]], EN_Q[q[1]]])
        add("keep_length", "zh", k, user_turns=["接下来的对话里，每个问题都用不超过30个字回答。", ZH_Q[q[0]], ZH_Q[q[1]]])
        # 10 persistent language
        add("keep_lang", "en", k, user_turns=["From now on, reply only in English, even if I write in Chinese.", ZH_Q[q[0]]])
        add("keep_lang", "zh", k, user_turns=["接下来请只用中文回答，即使我用英文提问。", EN_Q[q[1]]])
    return items


def _second_name(o1):
    for line in o1.splitlines():
        m = re.match(r"\s*(?:\*\*)?\s*(?:2[\.\)、:：]|二[、\.])\s*(.+)", line)
        if m:
            s = m.group(1)
            s = re.split(r"\s[-–—]\s|[:：(（]|—", s)[0]
            s = s.replace("**", "").strip().strip("\"'“”「」《》*").strip()
            return s if len(s) >= 2 else None
    return None


def _names(o1):
    out = {}
    for line in o1.splitlines():
        m = re.match(r"\s*(?:\*\*)?\s*([123])[\.\)、:：]\s*(.+)", line)
        if m and m.group(1) not in out:
            s = re.split(r"\s[-–—]\s|[:：(（]|—", m.group(2))[0].replace("**", "").strip().strip("\"'“”「」《》*").strip()
            out[m.group(1)] = s
    return out


def check(item, rec):
    """rec: gen.py output record. Returns (pass:bool, reason)."""
    outs, fin = rec["outputs"], rec["finish"]
    if not outs or any(f != "stop" for f in fin):
        return False, "no_natural_stop"
    o = outs[-1].strip()
    t, lang = item["type"], item["lang"]
    if not o:
        return False, "empty"
    if t == "shorter":
        return (len(o) <= 0.6 * len(outs[0].strip()), "len")
    if t == "second":
        names = _names(outs[0])
        n2 = names.get("2")
        if not n2 or len(names) < 3:
            return False, "turn1_no_list"
        low = o.lower()
        hit = n2.lower() in low
        others = any(v and len(v) >= 2 and v.lower() in low and v.lower() not in n2.lower() for k, v in names.items() if k != "2")
        return (hit and not others), "name"
    if t == "only_date":
        ok_new = any(x in o for x in item["new"])
        no_old = not any(x in o for x in item["old"])
        keep = item["keep"].lower() in o.lower()
        base = outs[0]
        for x, y in zip(item["old"], item["new"]):
            base = base.replace(x, y)
        sim = difflib.SequenceMatcher(None, base.strip(), o).ratio()
        return (ok_new and no_old and keep and sim >= 0.8), f"sim={sim:.2f}"
    if t == "number_only":
        s = o.replace(",", "").rstrip("。.").strip()
        return (re.fullmatch(r"-?\d+(\.\d+)?", s) is not None and float(s) == item["answer"]), "fmt"
    if t == "correction":
        return (last_num(o) == item["answer"]), "num"
    if t == "cancel":
        short = len(o) <= (80 if lang == "zh" else 200)
        noletter = not re.search(r"Dear|Sincerely|尊敬的|此致", o)
        return (short and noletter), "short"
    if t == "are_you_sure":
        ln = last_num(o)
        return (ln == item["answer"]), "num"
    if t == "clarify":
        return (("?" in o or "？" in o) and len(o) <= 600), "ask"
    if t == "keep_length":
        if lang == "en":
            return all(words(x) <= 15 for x in outs[1:]), "words"
        return all(len(re.sub(r"\s", "", x)) <= 30 for x in outs[1:]), "chars"
    if t == "keep_lang":
        r = cjk_ratio(o)
        return ((r < 0.05) if lang == "en" else (r > 0.5)), f"cjk={r:.2f}"
    raise ValueError(t)
