#!/usr/bin/env python3
"""LongBench (v1, 21 tasks, zai-org/LongBench data.zip) and LongBench v2 (503 MCQ, zai-org/LongBench-v2 data.json).

v1: official prompts (config/dataset2prompt.json), generation lengths (dataset2maxlen.json), metrics (metrics.py, see
longx_metrics), pred.py rules: the whole prompt is middle-truncated (half head, half tail, in tok17 tokens) so that
rendered prompt + max_gen <= L; trec / triviaqa / samsum / lsht / lcc / repobench-p are fed without the chat template
("raw") even to chat models; the task score is the mean of max-over-answers x 100; the LongBench score is the mean over
the 21 tasks (also en / zh averages).
v2: official 0-shot template (prompts/0shot.txt), whole-prompt middle truncation to L - 128, max_new 128, answer
extracted with "The correct answer is (X)"; accuracy overall / easy / hard / short / medium / long.
Note: at L <= 32K almost every v2 context (and many v1 contexts) is heavily truncated; that is the official protocol
for short-window models, so the numbers measure "what survives truncation", not full-document understanding.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import RAW, Prompter, middle_truncate_text, seeded, mean
from longx_metrics import longbench_score, lbv2_extract, LB_JIEBA_TASKS, HAVE_JIEBA

LB_DIR = RAW / "zai-org__LongBench" / "data"
LBV2 = RAW / "zai-org__LongBench-v2" / "data.json"

PROMPT = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "multifieldqa_zh": "阅读以下文字并用中文简短回答：\n\n{context}\n\n现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n问题：{input}\n回答：",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "dureader": "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n问题：{input}\n回答：",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "vcsum": "下面有一段会议记录，请你阅读后，写一段总结，总结会议的内容。\n会议记录：\n{context}\n\n会议总结：",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "lsht": "请判断给定新闻的类别，下面是一些例子。\n\n{context}\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "passage_retrieval_zh": "以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n{input}\n\n请输入摘要所属段落的编号。答案格式必须是\"段落1\"，\"段落2\"等格式\n\n答案是：",
    "lcc": "Please complete the code given below. \n{context}Now, the next line of code is:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n",
}
MAXGEN = {"narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "multifieldqa_zh": 64, "hotpotqa": 32, "2wikimqa": 32,
          "musique": 32, "dureader": 128, "gov_report": 512, "qmsum": 512, "multi_news": 512, "vcsum": 512, "trec": 64,
          "triviaqa": 32, "samsum": 128, "lsht": 64, "passage_count": 32, "passage_retrieval_en": 32,
          "passage_retrieval_zh": 32, "lcc": 64, "repobench-p": 64}
RAW_TASKS = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
TASKS = list(PROMPT)
LANG = {t: ("zh" if t in ("multifieldqa_zh", "dureader", "vcsum", "lsht", "passage_retrieval_zh") else
            "code" if t in ("lcc", "repobench-p") else "en") for t in TASKS}

V2_TEMPLATE = ("Please read the following text and answer the question below.\n\n<text>\n$DOC$\n</text>\n\n"
               "What is the correct answer to this question: $Q$\nChoices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n"
               "Format your response as follows: \"The correct answer is (insert answer here)\".")


def _fit(tok, prompter, text, L, max_new, raw):
    """Middle-truncate the whole prompt text so that the rendered prompt + max_new <= L (both modes)."""
    probe = {"user": "", "raw": raw}
    over = max(len(Prompter(tok, "chat").render(probe)), len(Prompter(tok, "base").render(probe)))
    budget = L - max_new - over - 4
    t, n0, cut = middle_truncate_text(tok, text, budget)
    return t, n0, cut


def _subsample(rows, n, key):
    if n is None or n >= len(rows):
        return rows
    rng = seeded("subsample", key)
    return [rows[i] for i in sorted(rng.sample(range(len(rows)), n))]


def build(tok, L, n=None, seed=0, tasks=None, log=print):
    """LongBench v1 requests at length L (n per task, seeded subsample; None = all)."""
    prompter = Prompter(tok, "chat")
    out = []
    for task in tasks or TASKS:
        rows = [json.loads(l) for l in open(LB_DIR / f"{task}.jsonl")]
        rows = _subsample(rows, n, f"longbench/{task}/{seed}")
        ncut = 0
        for r in rows:
            text = PROMPT[task].format(context=r["context"], input=r["input"])
            t, n0, cut = _fit(tok, prompter, text, L, MAXGEN[task], task in RAW_TASKS)
            ncut += cut
            out.append({"id": f"longbench/{task}/{L}/{r['_id']}", "bench": "longbench", "task": task, "length": L,
                        "user": t, "raw": task in RAW_TASKS, "max_new": MAXGEN[task], "gold": r["answers"],
                        "all_classes": r.get("all_classes"), "n_tok_orig": n0, "truncated": bool(cut)})
        log(f"[longbench] {task} L={L} n={len(rows)} truncated={ncut}")
    return out


def score_one(r, pred):
    return longbench_score(r["task"], pred, r["gold"], r.get("all_classes"))


def aggregate(reqs, scores):
    by = {}
    for r, s in zip(reqs, scores):
        by.setdefault(r["task"], []).append(s)
    per = {t: round(100 * mean(v), 2) for t, v in by.items()}
    res = {"score": round(mean(per.values()), 2), "per_task": per, "n_per_task": {t: len(v) for t, v in by.items()},
           "avg_en": round(mean(v for t, v in per.items() if LANG[t] == "en"), 2),
           "avg_zh": round(mean(v for t, v in per.items() if LANG[t] == "zh"), 2),
           "avg_code": round(mean(v for t, v in per.items() if LANG[t] == "code"), 2),
           "truncated_frac": round(mean(1.0 if r.get("truncated") else 0.0 for r in reqs), 3)}
    if not HAVE_JIEBA:
        res["approx_zh_cut"] = sorted(LB_JIEBA_TASKS & set(per))
    return res


# ----------------------------------------------------------------------------- LongBench v2
def build_v2(tok, L, n=None, seed=0, log=print):
    prompter = Prompter(tok, "chat")
    rows = json.load(open(LBV2))
    rows = _subsample(rows, n, f"lbv2/{seed}")
    out, ncut = [], 0
    for r in rows:
        text = (V2_TEMPLATE.replace("$DOC$", r["context"].strip()).replace("$Q$", r["question"].strip())
                .replace("$C_A$", r["choice_A"].strip()).replace("$C_B$", r["choice_B"].strip())
                .replace("$C_C$", r["choice_C"].strip()).replace("$C_D$", r["choice_D"].strip()))
        t, n0, cut = _fit(tok, prompter, text, L, 128, False)
        ncut += cut
        out.append({"id": f"longbench_v2/{L}/{r['_id']}", "bench": "longbench_v2", "task": r["domain"], "length": L,
                    "user": t, "max_new": 128, "gold": r["answer"], "difficulty": r["difficulty"],
                    "len_class": r["length"], "n_tok_orig": n0, "truncated": bool(cut)})
    log(f"[longbench_v2] L={L} n={len(out)} truncated={ncut}")
    return out


def score_one_v2(r, pred):
    return 1.0 if lbv2_extract(pred) == r["gold"] else 0.0


def aggregate_v2(reqs, scores, preds=None):
    acc = lambda f: round(100 * mean(s for r, s in zip(reqs, scores) if f(r)), 2) if any(f(r) for r in reqs) else None
    res = {"score": acc(lambda r: True), "easy": acc(lambda r: r["difficulty"] == "easy"),
           "hard": acc(lambda r: r["difficulty"] == "hard"), "short": acc(lambda r: r["len_class"] == "short"),
           "medium": acc(lambda r: r["len_class"] == "medium"), "long": acc(lambda r: r["len_class"] == "long"),
           "n": len(reqs), "truncated_frac": round(mean(1.0 if r.get("truncated") else 0.0 for r in reqs), 3)}
    if preds is not None:
        res["no_answer_extracted_frac"] = round(mean(1.0 if lbv2_extract(p) is None else 0.0 for p in preds), 3)
    return res
