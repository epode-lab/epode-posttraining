#!/usr/bin/env python3
"""Official-metric re-implementations for LongBench (metrics.py), LongBench v2, MRCR, InfiniteBench.

Dependencies of the official code that are NOT installed on the pod and how they are replaced (pure Python, no download):
  * fuzzywuzzy.fuzz.ratio  -> difflib.SequenceMatcher ratio rounded to int (identical to fuzzywuzzy's pure-Python path)
  * rouge (pltrdy, 1.0.1) rouge-l f -> re-implemented below (sentence split on ".", exclusive summary-level union LCS)
  * jieba (Chinese word cut)       -> used if importable; otherwise a fallback cut (runs of CJK characters cut into
                                      single characters, latin/digit runs kept as words). Scores of the three Chinese
                                      LongBench tasks that use jieba (multifieldqa_zh, dureader, vcsum) are then marked
                                      "approx_zh_cut" in the results and are not comparable to published numbers.
"""
import re, string
from collections import Counter
from difflib import SequenceMatcher

try:
    import jieba                               # noqa: F401
    jieba.setLogLevel(60)
    HAVE_JIEBA = True
except Exception:
    HAVE_JIEBA = False

_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]|[A-Za-z0-9_]+|\S")


def zh_cut(s):
    if HAVE_JIEBA:
        import jieba
        return list(jieba.cut(s, cut_all=False))
    return _CJK.findall(s)


# ----------------------------------------------------------------------------- LongBench metrics.py
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


CN_PUNC = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."


def normalize_zh_answer(s):
    allp = set(string.punctuation + CN_PUNC)
    return "".join("".join(ch for ch in s.lower() if ch not in allp).split())


def f1_tokens(pred, gt):
    common = Counter(pred) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(pred), same / len(gt)
    return 2 * p * r / (p + r)


def qa_f1_score(pred, gt, **kw):
    return f1_tokens(normalize_answer(pred).split(), normalize_answer(gt).split())


def qa_f1_zh_score(pred, gt, **kw):
    pt = [t for t in (normalize_zh_answer(x) for x in zh_cut(pred)) if t]
    gtt = [t for t in (normalize_zh_answer(x) for x in zh_cut(gt)) if t]
    return f1_tokens(pt, gtt)


def _lcs_words(x, y):
    """Words of one LCS of x (reference) and y (hypothesis), with pltrdy's back-tracking tie rule."""
    n, m = len(x), len(y)
    t = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        xi, ti, tp = x[i - 1], t[i], t[i - 1]
        for j in range(1, m + 1):
            ti[j] = tp[j - 1] + 1 if xi == y[j - 1] else (tp[j] if tp[j] > ti[j - 1] else ti[j - 1])
    out, i, j = [], n, m
    while i > 0 and j > 0:
        if x[i - 1] == y[j - 1]:
            out.append(x[i - 1]); i -= 1; j -= 1
        elif t[i - 1][j] > t[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def rouge_l_f(hyp, ref):
    """pltrdy rouge 1.0.1 Rouge().get_scores([hyp], [ref])[0]['rouge-l']['f'] (exclusive=True). Empty -> 0.0
    (LongBench's rouge_score catches the exception and returns 0)."""
    hs = [" ".join(s.split()) for s in hyp.split(".") if len(s) > 0]
    rs = [" ".join(s.split()) for s in ref.split(".") if len(s) > 0]
    hs, rs = [s for s in hs], [s for s in rs]
    if not hs or not rs or not hyp.strip() or not ref.strip():
        return 0.0
    words = lambda ss: [w for s in ss for w in s.split(" ")]
    m, n = len(set(words(rs))), len(set(words(hs)))
    union = set()
    llcs = 0
    for r in rs:
        prev = len(union)
        rw = r.split(" ")
        for h in hs:
            union |= set(_lcs_words(rw, h.split(" ")))
        llcs += len(union) - prev
    if m == 0 or n == 0:
        return 0.0
    r_lcs, p_lcs = llcs / m, llcs / n
    return 2.0 * ((p_lcs * r_lcs) / (p_lcs + r_lcs + 1e-8))


def rouge_score(pred, gt, **kw):
    try:
        return rouge_l_f(pred, gt)
    except Exception:
        return 0.0


def rouge_zh_score(pred, gt, **kw):
    return rouge_score(" ".join(zh_cut(pred)), " ".join(zh_cut(gt)))


def classification_score(pred, gt, **kw):
    em = [c for c in kw["all_classes"] if c in pred]
    for t in list(em):
        if t in gt and t != gt:
            em.remove(t)
    return 1.0 / len(em) if gt in em else 0.0


def retrieval_score(pred, gt, **kw):
    gid = re.findall(r"Paragraph (\d+)", gt)[0]
    nums = re.findall(r"\d+", pred)
    return 0.0 if not nums else sum(1 for x in nums if x == gid) / len(nums)


def retrieval_zh_score(pred, gt, **kw):
    gid = re.findall(r"段落(\d+)", gt)[0]
    nums = re.findall(r"\d+", pred)
    return 0.0 if not nums else sum(1 for x in nums if x == gid) / len(nums)


def count_score(pred, gt, **kw):
    nums = re.findall(r"\d+", pred)
    return 0.0 if not nums else sum(1 for x in nums if x == str(gt)) / len(nums)


def fuzz_ratio(a, b):
    if a == b:
        return 100
    if not a or not b:
        return 0
    return int(round(100 * SequenceMatcher(None, a, b).ratio()))


def code_sim_score(pred, gt, **kw):
    line = ""
    for l in pred.lstrip("\n").split("\n"):
        if "`" not in l and "#" not in l and "//" not in l:
            line = l
            break
    return fuzz_ratio(line, gt) / 100


LB_METRIC = {
    "narrativeqa": qa_f1_score, "qasper": qa_f1_score, "multifieldqa_en": qa_f1_score, "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score, "2wikimqa": qa_f1_score, "musique": qa_f1_score, "dureader": rouge_zh_score,
    "gov_report": rouge_score, "qmsum": rouge_score, "multi_news": rouge_score, "vcsum": rouge_zh_score,
    "trec": classification_score, "triviaqa": qa_f1_score, "samsum": rouge_score, "lsht": classification_score,
    "passage_retrieval_en": retrieval_score, "passage_count": count_score, "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score, "repobench-p": code_sim_score,
}
LB_JIEBA_TASKS = {"multifieldqa_zh", "dureader", "vcsum"}


def longbench_score(task, pred, answers, all_classes):
    """LongBench eval.py scorer: first-line cut for the few-shot tasks, max over ground truths."""
    if task in ("trec", "triviaqa", "samsum", "lsht"):
        pred = pred.lstrip("\n").split("\n")[0]
    return max(LB_METRIC[task](pred, gt, all_classes=all_classes) for gt in answers)


# ----------------------------------------------------------------------------- LongBench v2
def lbv2_extract(resp):
    resp = resp.replace("*", "")
    m = re.search(r"The correct answer is \(([A-D])\)", resp) or re.search(r"The correct answer is ([A-D])", resp)
    return m.group(1) if m else None


# ----------------------------------------------------------------------------- MRCR (openai/mrcr README)
def mrcr_grade(response, answer, prefix):
    if not response.startswith(prefix):
        return 0.0
    return float(SequenceMatcher(None, response.removeprefix(prefix), answer.removeprefix(prefix)).ratio())


# ----------------------------------------------------------------------------- InfiniteBench (compute_scores.py)
def first_int_match(pred):
    for item in re.split("[^0-9]", pred):
        if item != "":
            return item
    return ""


def ib_score(task, pred, answer, options=None):
    label = answer[0] if isinstance(answer, list) else answer
    if task in ("passkey", "number_string"):
        return float(str(label) == first_int_match(pred))
    if task == "kv_retrieval":
        for c in ["\n", ":", '"', "'", ".", ",", "?", "!", "{", "}"]:
            pred = pred.replace(c, " ")
        return float(str(label) in pred.split())
    if task == "math_find":
        m = re.search(r"-?\d+(?:\.\d+)?", pred)
        if not m:
            return 0.0
        try:
            return float(abs(float(m.group(0)) - float(label)) < 1e-6)
        except ValueError:
            return 0.0
    if task in ("longbook_choice_eng", "code_debug"):
        gold_letter = "ABCD"[options.index(label)] if options and label in options else str(label)
        p = pred.strip()
        if not p:
            return 0.0
        if p[0] in "ABCD" and (len(p) == 1 or not p[1].isalpha()):
            return float(p[0] == gold_letter)
        m = re.search(r"\b(?:answer is|Answer:)\s*\(?([A-D])\b", p) or re.search(r"\b([A-D])[.)]", p)
        if m:
            return float(m.group(1) == gold_letter)
        return float(str(label) in p)
    if task == "longbook_qa_chn":
        # InfiniteBench qa_f1_score_zh: character-level F1 after Chinese normalisation
        return max(f1_tokens(list(normalize_zh_answer(pred)), list(normalize_zh_answer(str(a)))) for a in answer)
    raise KeyError(task)
