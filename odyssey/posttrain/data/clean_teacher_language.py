"""clean_teacher_language.py SRC.jsonl CLEAN.jsonl REPORT.json: audit the Odyssey teacher set (teacher_out_all.jsonl): for every user turn and the teacher's reply to it, the language of each and
their word overlap against a shuffled baseline (misaligned pairs look like the shuffled ones). Writes a clean copy without the rows
that have any language-mismatched turn (an English prompt answered in Chinese or the reverse), and a report. CPU only."""
import json, random, re, sys
from collections import Counter

CJK = re.compile(r"[\u4e00-\u9fff]"); LAT = re.compile(r"[A-Za-z]"); WORD = re.compile(r"[a-z]{4,}")
STOP = set("this that with from have what your will would there their about which when where were been into more than then them they these those such some also only just very like each other could should does make made many most much over said same time well even back after before first because between being both here know need take used using want while whom write answer question please".split())
CODEY = re.compile(r"```|\bdef |\bclass |\breturn\b|[{};]\s*$", re.M)


def lang(t):
    c, l = len(CJK.findall(t)), len(LAT.findall(t))
    if c + l < 8: return "?"
    return "zh" if c / (c + l) > 0.3 else "en"


def words(t): return {w for w in WORD.findall(t.lower()) if w not in STOP}


def ov(u, a):
    w = words(u); return len(w & words(a)) / len(w) if len(w) >= 6 else None


src, out_clean, out_rep = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(src)]
turns = []                                  # (row index, turn index, prompt lang, reply lang, prompt, reply)
for i, r in enumerate(rows):
    m = r["teacher"]["messages"]
    for k in range(len(m) - 1):
        if m[k]["role"] == "user" and m[k + 1]["role"] == "assistant":
            turns.append((i, k, lang(m[k]["content"]), lang(m[k + 1]["content"]), m[k]["content"], m[k + 1]["content"]))
rep = {"rows": len(rows), "turns": len(turns)}
rep["languages"] = {f"{a}->{b}": n for (a, b), n in Counter((t[2], t[3]) for t in turns).most_common()}
mism = {t[0] for t in turns if {t[2], t[3]} == {"en", "zh"}}
en = [t for t in turns if t[2] == "en" and t[3] == "en"]
real = [ov(t[4], t[5]) for t in en]
random.seed(0); sh = [t[5] for t in en]; random.shuffle(sh)
base = sorted(x for x in (ov(t[4], s) for t, s in zip(en, sh)) if x is not None)
thr = base[int(0.5 * len(base))]           # at or below the shuffled median = looks unrelated
q = lambda v: [round(sorted(v)[int(len(v) * f)], 3) for f in (0.05, 0.1, 0.25, 0.5)]
rv = [x for x in real if x is not None]
rep["en_en_overlap_quantiles_5_10_25_50"] = {"real": q(rv), "shuffled": q(base), "threshold": round(thr, 3)}
mis_al = {t[0] for t, x in zip(en, real) if x is not None and x <= thr and not CODEY.search(t[5])}
rep["en_en_turns_scored"] = len(rv); rep["rows_language_mismatch"] = len(mism); rep["rows_low_overlap"] = len(mis_al)
src_of = lambda i: rows[i].get("source", "").split(":")[0]
rep["mismatch_by_source"] = Counter(src_of(i) for i in mism).most_common(8)
rep["low_overlap_by_source"] = Counter(src_of(i) for i in mis_al).most_common(8)
random.seed(1)
rep["examples_mismatch"] = [(rows[t[0]]["id"], t[4][:140], t[5][:140]) for t in random.sample([t for t in turns if t[0] in mism and {t[2], t[3]} == {"en", "zh"}], 4)]
rep["examples_low_overlap"] = [(rows[t[0]]["id"], t[4][:140], t[5][:140]) for t, x in random.sample([(t, x) for t, x in zip(en, real) if t[0] in mis_al and x is not None and x <= thr], 4)]
drop = mism          # low overlap is reported only: spot checks show aligned maths (symbol-only answers) and format-constrained replies
with open(out_clean, "w") as f:
    for i, r in enumerate(rows):
        if i not in drop: f.write(json.dumps(r, ensure_ascii=False) + "\n")
rep["rows_dropped"] = len(drop); rep["rows_kept"] = len(rows) - len(drop)
json.dump(rep, open(out_rep, "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in rep.items() if not k.startswith("examples")}, ensure_ascii=False))
for e in rep["examples_mismatch"] + rep["examples_low_overlap"]: print("EX", e[0], "| Q:", e[1].replace("\n", " "), "| A:", e[2].replace("\n", " "))
