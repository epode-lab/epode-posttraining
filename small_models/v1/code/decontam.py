"""decontam.py — benchmark contamination index (spec section 4.2), built BEFORE any training sample is selected.

build: python decontam.py build OUT.pkl   reads every evaluation set below (public HF copies) and stores
       English word 13-grams and Chinese character 25-grams (stable 8-byte blake2b hashes) plus a per-set report.
use:   idx = Index.load(OUT.pkl); idx.hits(text) -> number of indexed n-grams the text contains (0 = clean).

Limits (written down, not hidden): n-gram overlap does not catch paraphrases, re-numbered variants or translated items;
items shorter than 13 words / 25 Chinese characters are indexed as one whole-item gram (exact match only).
"""
import hashlib, json, pickle, re, sys, time

N_EN, N_ZH = 13, 25
CJK = re.compile(r"[\u4e00-\u9fff]")
WORD = re.compile(r"[a-z0-9]+")


def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def grams(text):
    t = text.lower()
    out = set()
    w = WORD.findall(t)
    if len(w) >= N_EN:
        out.update(h(" ".join(w[i:i + N_EN])) for i in range(len(w) - N_EN + 1))
    elif len(w) >= 6:
        out.add(h("W:" + " ".join(w)))
    z = "".join(CJK.findall(text))
    if len(z) >= N_ZH:
        out.update(h("Z:" + z[i:i + N_ZH]) for i in range(len(z) - N_ZH + 1))
    elif len(z) >= 10:
        out.add(h("Z:" + z))
    return out


def _mc(q, opts):
    return q + "\n" + "\n".join(str(o) for o in opts)


# (name, repo, configs or None, splits, text function)
EVAL_SETS = [
    ("gsm8k", "openai/gsm8k", ["main"], ["test"], lambda r: r["question"] + "\n" + r["answer"]),
    ("math500", "HuggingFaceH4/MATH-500", None, ["test"], lambda r: r["problem"] + "\n" + r["solution"]),
    ("hendrycks_math", "EleutherAI/hendrycks_math", ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
     "number_theory", "prealgebra", "precalculus"], ["test"], lambda r: r["problem"] + "\n" + r["solution"]),
    ("gsm_plus", "qintongli/GSM-Plus", None, ["test", "testmini"], lambda r: r["question"]),
    ("humaneval", "openai/openai_humaneval", None, ["test"], lambda r: r["prompt"] + r["canonical_solution"]),
    ("mbpp", "google-research-datasets/mbpp", ["full"], ["test", "validation", "prompt"], lambda r: r["text"] + "\n" + r["code"]),
    ("ifeval", "google/IFEval", None, ["train"], lambda r: r["prompt"]),
    ("mmlu", "cais/mmlu", ["all"], ["test", "dev", "validation"], lambda r: _mc(r["question"], r["choices"])),
    ("mmlu_pro", "TIGER-Lab/MMLU-Pro", None, ["test", "validation"], lambda r: _mc(r["question"], r["options"])),
    ("ceval", "ceval/ceval-exam", "ALL", ["val", "test", "dev"], lambda r: _mc(r["question"], [r["A"], r["B"], r["C"], r["D"]])),
    ("cmmlu", "haonan-li/cmmlu", "ALL", ["test", "dev"], lambda r: _mc(r["Question"], [r["A"], r["B"], r["C"], r["D"]])),
    ("arc", "allenai/ai2_arc", ["ARC-Easy", "ARC-Challenge"], ["test", "validation"], lambda r: _mc(r["question"], r["choices"]["text"])),
    ("boolq", "google/boolq", None, ["validation"], lambda r: r["passage"] + "\n" + r["question"]),
    ("openbookqa", "allenai/openbookqa", ["main"], ["test", "validation"], lambda r: _mc(r["question_stem"], r["choices"]["text"])),
    ("sciq", "allenai/sciq", None, ["test", "validation"], lambda r: r["question"] + "\n" + r["support"] + "\n" + r["correct_answer"]),
    ("hellaswag", "Rowan/hellaswag", None, ["validation"], lambda r: r["ctx"] + " " + " ".join(r["endings"])),
    ("winogrande", "allenai/winogrande", ["winogrande_xl"], ["validation"], lambda r: r["sentence"]),
    ("piqa", "ybisk/piqa", None, ["validation"], lambda r: r["goal"] + "\n" + r["sol1"] + "\n" + r["sol2"]),
]


class Index:
    def __init__(self, s, report):
        self.s, self.report = s, report

    @staticmethod
    def load(p):
        d = pickle.load(open(p, "rb"))
        return Index(d["grams"], d["report"])

    def hits(self, text):
        return sum(1 for g in grams(text) if g in self.s)


def build(out, extra_jsonl=()):
    from datasets import load_dataset, get_dataset_config_names
    allg, report = set(), {}
    for name, repo, cfgs, splits, fn in EVAL_SETS:
        t0 = time.time(); n = 0; err = []
        try:
            cl = get_dataset_config_names(repo) if cfgs == "ALL" else (cfgs or [None])
        except Exception as e:
            report[name] = dict(error=repr(e)[:300]); print(name, "FAILED", repr(e)[:200], flush=True); continue
        for c in cl:
            for sp in splits:
                try:
                    ds = load_dataset(repo, c, split=sp)
                except Exception as e:
                    err.append(f"{c}/{sp}: {repr(e)[:120]}"); continue
                for r in ds:
                    try:
                        allg |= grams(fn(r)); n += 1
                    except Exception as e:
                        err.append(repr(e)[:80]); break
        report[name] = dict(repo=repo, items=n, seconds=round(time.time() - t0), errors=err[:5], n_errors=len(err))
        print(name, n, "items", len(allg), "grams total", f"{time.time() - t0:.0f}s", ("errors %d" % len(err)) if err else "", flush=True)
    for p in extra_jsonl:                      # local private eval sets: one {"text": ...} per line
        n = 0
        for line in open(p):
            allg |= grams(json.loads(line)["text"]); n += 1
        report["local:" + p] = dict(items=n)
    pickle.dump(dict(grams=allg, report=report), open(out, "wb"))
    json.dump(report, open(out + ".report.json", "w"), indent=1)
    print("index grams", len(allg), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3:])


# Sets whose loaders run dataset-repo code or need a newer datasets version: read their plain files instead
# (the auto-converted parquet branch, or the raw jsonl), never execute downloaded code.
EXTRA = [
    ("ifeval", "google/IFEval", "file:ifeval_input_data.jsonl", lambda r: r["prompt"]),
    ("piqa", "ybisk/piqa", "parquet:plain_text/validation", lambda r: r["goal"] + "\n" + r["sol1"] + "\n" + r["sol2"]),
    ("openbookqa_test", "allenai/openbookqa", "parquet:main/test", lambda r: _mc(r["question_stem"], r["choices"]["text"])),
    ("cmmlu", "haonan-li/cmmlu", "zip:cmmlu_v1_0_1.zip", lambda r: _mc(r["Question"], [r["A"], r["B"], r["C"], r["D"]])),
]


def extend(src, out):
    import fnmatch
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    d = pickle.load(open(src, "rb")); allg, report = d["grams"], d["report"]
    api = HfApi()
    for name, repo, how, fn in EXTRA:
        t0 = time.time(); n = 0
        try:
            if how.startswith("zip:"):                         # CSV files inside a zip (test/ and dev/), read as data
                import csv, io, zipfile
                p = hf_hub_download(repo, how[4:], repo_type="dataset")
                rows = []
                with zipfile.ZipFile(p) as z:
                    for nm in z.namelist():
                        if nm.endswith(".csv"):
                            rows += list(csv.DictReader(io.TextIOWrapper(z.open(nm), encoding="utf-8")))
            elif how.startswith("file:"):
                p = hf_hub_download(repo, how[5:], repo_type="dataset")
                rows = [json.loads(l) for l in open(p)]
            else:
                pat = how[8:]
                files = [f for f in api.list_repo_files(repo, repo_type="dataset", revision="refs/convert/parquet")
                         if f.endswith(".parquet") and fnmatch.fnmatch(f.rsplit("/", 1)[0], pat)]
                rows = []
                for f in files:
                    p = hf_hub_download(repo, f, repo_type="dataset", revision="refs/convert/parquet")
                    rows += pq.read_table(p).to_pylist()
            for r in rows:
                allg |= grams(fn(r)); n += 1
            report[name] = dict(repo=repo, items=n, via=how, seconds=round(time.time() - t0))
        except Exception as e:
            report[name] = dict(repo=repo, error=repr(e)[:300], via=how)
        print(name, n, "items", report[name].get("error", ""), flush=True)
    pickle.dump(dict(grams=allg, report=report), open(out, "wb"))
    json.dump(report, open(out + ".report.json", "w"), indent=1)
    print("index grams", len(allg), flush=True)


if __name__ == "__main__" and sys.argv[1] == "extend":
    extend(sys.argv[2], sys.argv[3])
