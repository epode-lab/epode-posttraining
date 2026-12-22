"""Chat-quality prompt scripts for Saga Chat v2 (2026-11-28. Saga Chat (chat1) ties DPO v3m
pairwise (17 wins / 9 losses / 160 ties) but trails on MT-Bench score and Chinese casual chat (3 / 6). This makes the user side of
realistic 1-3 turn conversations, written by the teacher (Qwen3.8-Flash-Next) from seeds: language (zh / en), scenario
(casual chat, emotional support, life advice, explanations, writing, rewriting, opinions, study help, planning ...), persona and
number of user turns. Later user turns follow up naturally (more detail, push back, share more, change a constraint).
Stage 1 of chat2.sh: these meta prompts go to gen_chat.py; parse_chat5.py turns the replies into user scripts.
usage: build_chat5.py OUT.jsonl N_ZH N_EN"""
import json, random, sys
OUT, NZ, NE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = random.Random(int(__import__("os").environ.get("CHAT5_SEED", "20261128")))
ZH_CAT = [('日常闲聊（聊天气、美食、电影、周末安排、宠物、兴趣爱好等，轻松自然）', 5), ('情绪倾诉与情感支持（压力、失恋、孤独、焦虑、和家人或朋友的矛盾、失去亲人等）', 5),
          ('生活建议（旅行、理财、健康、育儿、装修、买东西）', 4), ('职场与学业（面试、和同事相处、跳槽、考研、选专业、时间管理）', 4),
          ('知识讲解（科学、历史、经济、法律常识、技术概念，用通俗的话讲清楚）', 4), ('写作与创作（诗词、文案、祝福语、故事、演讲稿、邮件）', 3),
          ('改写润色（把一段文字改得更正式/更口语/更简洁/更有感染力，用户会给出原文）', 3), ('观点讨论（社会现象、选择难题，希望听到有理有据的看法）', 3),
          ('实用规划（行程、学习计划、健身计划、活动策划）', 3), ('人际沟通（怎么回消息、怎么开口拒绝、怎么道歉、怎么安慰别人）', 3)]
# round 2 (CHAT5_EXTRA=1): the MT-Bench categories round 1 lacked (maths, code, reasoning, extraction, STEM, role-play)
ZH_X = [('数学题（应用题、概率、几何、方程，用户希望一步步讲清楚并给出准确答案）', 4), ('编程问题（写一个小函数、找出代码里的错误、解释一段代码，用户会贴出代码或需求）', 4),
        ('推理与逻辑题（谜题、条件推理、找规律，需要严谨推理）', 3), ('信息抽取与总结（用户贴一段文字或表格，要求提取要点、整理成列表或 JSON、回答其中的问题）', 4),
        ('理科问题（物理、化学、生物、工程，需要准确的解释或计算）', 3), ('角色扮演（让助手扮演面试官、历史人物、老师、客服等角色对话）', 2)]
EN_X = [('a maths problem (word problem, probability, geometry, equations) the user wants solved step by step with an exact answer', 4),
        ('a coding question (write a short function, find the bug in pasted code, explain a snippet)', 4),
        ('a reasoning or logic puzzle that needs careful step-by-step reasoning', 3),
        ('extraction / summarisation: the user pastes a passage or table and asks to pull out facts, structure it as a list or JSON, or answer questions about it', 4),
        ('a STEM question (physics, chemistry, biology, engineering) needing a precise explanation or calculation', 3),
        ('role-play: the assistant plays an interviewer, a historical figure, a tutor, a customer-service agent ...', 2)]
if __import__('os').environ.get('CHAT5_EXTRA') == '1':
    ZH_CAT = ZH_CAT + ZH_X
EN_CAT = [('casual small talk (food, films, weekend plans, pets, hobbies), relaxed and natural', 4), ('emotional support (stress, a breakup, loneliness, anxiety, grief, conflict with family or friends)', 5),
          ('practical life advice (travel, money, health, parenting, home, shopping)', 4), ('work and study (interviews, coworkers, changing jobs, exams, choosing a major, time management)', 4),
          ('explaining something clearly (science, history, economics, law basics, tech concepts)', 4), ('writing help (a poem, a toast, a short story, an email, a cover letter)', 3),
          ('rewriting a text the user pastes (more formal / casual / concise / persuasive)', 3), ('discussing an opinion or a hard choice, wanting a reasoned view', 3),
          ('planning (a trip itinerary, a study plan, a workout plan, an event)', 3), ('interpersonal communication (how to reply, say no, apologise, comfort someone)', 3)]
if __import__('os').environ.get('CHAT5_EXTRA') == '1': EN_CAT = EN_CAT + EN_X
ZH_P = ['大学生', '刚工作的年轻人', '退休老人', '新手妈妈', '程序员', '护士', '小店老板', '高中生', '中年上班族', '自由职业者', '外地来打工的人', '研究生', '全职爸爸', '销售', '老师']
EN_P = ['a college student', 'a new grad at their first job', 'a retiree', 'a new parent', 'a software engineer', 'a nurse', 'a small business owner',
        'a high school student', 'a mid-career office worker', 'a freelancer', 'an immigrant', 'a PhD student', 'a stay-at-home dad', 'a salesperson', 'a teacher']
ZH_M = ("请写出一个用户和 AI 助手真实对话中【用户这一方】说的话。\n场景：{cat}\n用户身份：{per}\n用户发言轮数：{k}\n要求：用自然的中文口语，具体、有细节，"
        "像真人在手机上打字；第一句就说清楚情况或需求，不要只打招呼；后面的每一轮要自然地接着聊（追问细节、表达不同意见、补充自己的情况或感受、改一个条件、"
        "让助手换个说法等），不依赖助手具体说了什么也能成立；不要出现“作为AI”之类的字眼。\n只输出 JSON：{{\"users\": [\"第1轮\", ...]}}")
EN_M = ("Write the USER side of a realistic conversation with an AI assistant.\nScenario: {cat}\nThe user is {per}.\nNumber of user turns: {k}\n"
        "Requirements: natural, specific, concrete English, like a real person typing on their phone; the first turn states the situation or "
        "need (not just a greeting); each later turn follows up naturally (asks for more detail, pushes back, shares more about themselves or "
        "how they feel, changes a constraint, asks to rephrase ...) and still makes sense whatever the assistant said.\n"
        "Output only JSON: {{\"users\": [\"turn 1\", ...]}}")


def pick(cats): return R.choices([c for c, _ in cats], [w for _, w in cats])[0]


rows = []
for i in range(NZ + NE):
    zh = i < NZ; k = R.choices([1, 2, 3], [3, 4, 3])[0]
    m = (ZH_M if zh else EN_M).format(cat=pick(ZH_CAT if zh else EN_CAT), per=R.choice(ZH_P if zh else EN_P), k=k)
    rows.append(dict(id=f'c5m-{i}', kind='chat5meta', lang='zh' if zh else 'en', lang_ok=True, nturns=k, messages=[dict(role='user', content=m)]))
R.shuffle(rows)
with open(OUT, 'w') as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + '\n')
print('CHAT5_META', len(rows), flush=True)
