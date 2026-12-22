#!/usr/bin/env python3
"""Dump every long-benchmark text (contexts, questions, answers) for 13-gram decontamination of training data.

Output: /data/pt/longctx/evaldata/decon_texts/<bench>.jsonl, one {"bench", "id", "text"} per line, plus manifest.json.
Identical contexts shared by several questions (InfiniteBench books, MRCR is unique anyway) are written once
(id "<task>/ctx/<sha1-16>") and each question/answer is its own small record ("<task>/<id>/qa"), which keeps the files
small without losing any n-gram. RULER / NIAH needles are random at evaluation time (nothing to decontaminate);
their fixed templates are dumped as "ruler_niah_templates", and the RULER qa_1 / qa_2 sources (SQuAD v2 dev, HotpotQA
dev) are dumped in full. The Gutenberg haystack books are public-domain filler, not test items: not dumped.
"""
import csv, glob, hashlib, json, os, re, sys, time
from pathlib import Path

ED = Path(os.environ.get("LONGX_EVALDATA", "/data/pt/longctx/evaldata"))
RAW, OUT = ED / "raw", ED / "decon_texts"
MRCR_MAX_CHARS = 1_000_000   # longx evaluates MRCR up to 128K tok17 tokens (~550K chars); rows above 1M chars skipped


class Dump:
    def __init__(self, bench):
        self.bench, self.n, self.bytes, self.seen = bench, 0, 0, set()
        OUT.mkdir(parents=True, exist_ok=True)
        self.tmp = OUT / f"{bench}.jsonl.partial"
        self.f = open(self.tmp, "w")

    def add(self, rid, text):
        if not text or not text.strip():
            return
        line = json.dumps({"bench": self.bench, "id": rid, "text": text}, ensure_ascii=False)
        self.f.write(line + "\n"); self.n += 1; self.bytes += len(line)

    def ctx(self, task, text):
        """Write a (possibly shared) context once; returns its id."""
        h = hashlib.sha1(text.encode()).hexdigest()[:16]
        rid = f"{task}/ctx/{h}"
        if h not in self.seen:
            self.seen.add(h); self.add(rid, text)
        return rid

    def close(self):
        self.f.close(); os.replace(self.tmp, OUT / f"{self.bench}.jsonl")
        print(f"[decon] {self.bench}: {self.n} records, {self.bytes / 2**20:.1f} MiB", flush=True)
        return {"records": self.n, "mib": round(self.bytes / 2**20, 2)}


def ans_text(a):
    if isinstance(a, list):
        return "\n".join(str(x) for x in a)
    return str(a)


def longbench():
    d = Dump("longbench")
    for p in sorted(glob.glob(str(RAW / "zai-org__LongBench/data/*.jsonl"))):
        task = Path(p).stem
        for l in open(p):
            r = json.loads(l)
            d.ctx(task.replace("_e", "") if task.endswith("_e") else task, r["context"])
            d.add(f"{task}/{r['_id']}/qa", (r.get("input") or "") + "\n" + ans_text(r.get("answers") or []))
    return d.close()


def longbench_v2():
    d = Dump("longbench_v2")
    for r in json.load(open(RAW / "zai-org__LongBench-v2/data.json")):
        d.ctx("lbv2", r["context"])
        q = "\n".join([r["question"]] + [f"({c}) {r['choice_' + c]}" for c in "ABCD"] + [f"answer {r['answer']}"])
        d.add(f"lbv2/{r['_id']}/qa", q)
    return d.close()


def mrcr():
    import pyarrow.parquet as pq
    d = Dump("mrcr"); skipped = 0
    for p in sorted(glob.glob(str(RAW / "openai__mrcr/*/*.parquet"))):
        t = pq.read_table(p)
        for i, r in enumerate(t.to_pylist()):
            if int(r["n_chars"]) > MRCR_MAX_CHARS:
                skipped += 1; continue
            msgs = json.loads(r["prompt"])
            rid = f"{Path(p).stem}/{i}"
            d.add(rid, "\n".join(m["content"] for m in msgs))
            d.add(rid + "/answer", r["answer"])
    out = d.close(); out["skipped_over_1M_chars"] = skipped
    return out


IB_TASKS = ["passkey", "number_string", "kv_retrieval", "longbook_choice_eng", "longbook_qa_chn", "code_debug", "math_find"]


def infinitebench():
    d = Dump("infinitebench")
    for task in IB_TASKS:
        p = RAW / "xinrongzhang2022__InfiniteBench" / f"{task}.jsonl"
        for l in open(p):
            r = json.loads(l)
            ctx = r["context"]
            if task in ("passkey", "number_string"):
                # long repetitions of 5 noise sentences + one needle: keep each distinct sentence once, in order
                seen, keep = set(), []
                for s in re.split(r"(?<=\.)\s+", ctx):
                    if s not in seen:
                        seen.add(s); keep.append(s)
                ctx = " ".join(keep)
            d.ctx(task, ctx)
            opts = r.get("options") or []
            d.add(f"{task}/{r['id']}/qa", "\n".join([r.get("input") or ""] + [str(o) for o in opts] + [ans_text(r.get("answer"))]))
    return d.close()


def nolima():
    d = Dump("nolima")
    for p in sorted(glob.glob(str(RAW / "amodaresi__NoLiMa/needlesets/*.json"))):
        for g in json.load(open(p)):
            base = f"{Path(p).stem}/{g['id']}"
            d.add(base + "/template", (g.get("system_prompt") or "") + "\n" + g.get("task_template", ""))
            for tid, t in g.get("tests", {}).items():
                args = t.get("input_args", [])
                def fill(s):
                    for k, v in enumerate(args, 1):
                        s = s.replace("{%d}" % k, v)
                    return s
                txt = [fill(g["needle"])] + [fill(q) for q in g.get("questions", {}).values()]
                d.add(f"{base}/{tid}", "\n".join(txt + [", ".join(g.get("character_set", []))]))
    for p in sorted(glob.glob(str(RAW / "amodaresi__NoLiMa/haystack/rand_shuffle*/*.txt"))):
        d.add("haystack/" + "/".join(Path(p).parts[-2:]), open(p).read())
    return d.close()


def aa_lcr():
    d = Dump("aa_lcr")
    base = RAW / "ArtificialAnalysis__AA-LCR"
    for r in csv.DictReader(open(base / "AA-LCR_Dataset.csv")):
        d.add(f"q/{r['question_id']}", r["question"] + "\n" + r["answer"])
    for p in sorted(glob.glob(str(base / "extracted_text/unzipped/**/*.txt"), recursive=True)):
        d.ctx("doc", open(p, errors="replace").read())
    return d.close()


def ruler_qa_sources():
    import pyarrow.parquet as pq
    d = Dump("ruler_qa_sources")
    for p in glob.glob(str(RAW / "rajpurkar__squad_v2/*/validation-*.parquet")):
        for r in pq.read_table(p).to_pylist():
            d.ctx("squad_v2_dev", r["context"])
            d.add(f"squad_v2_dev/{r['id']}/qa", r["question"] + "\n" + "\n".join(sorted(set(r["answers"]["text"]))))
    for p in glob.glob(str(RAW / "hotpotqa__hotpot_qa/*/validation-*.parquet")):
        for r in pq.read_table(p).to_pylist():
            for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
                d.ctx("hotpotqa_dev", title + "\n" + "".join(sents))
            d.add(f"hotpotqa_dev/{r['id']}/qa", r["question"] + "\n" + r["answer"])
    return d.close()


def ruler_niah_templates():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import longx_ruler as R, longx_niah as N
    d = Dump("ruler_niah_templates")
    for name, t in R.TEMPLATES.items():
        d.add(f"ruler/{name}", t["template"] + "\n" + t["answer_prefix"])
    for lang, t in N.NEEDLES.items():
        d.add(f"niah/{lang}", "\n".join(str(v) for v in t.values()))
    return d.close()


STEPS = {"longbench": longbench, "longbench_v2": longbench_v2, "mrcr": mrcr, "infinitebench": infinitebench,
         "nolima": nolima, "aa_lcr": aa_lcr, "ruler_qa_sources": ruler_qa_sources, "ruler_niah_templates": ruler_niah_templates}


def main():
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(STEPS)
    mp = OUT / "manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    for k in only:
        t0 = time.time()
        try:
            man[k] = STEPS[k]()
        except Exception as e:   # one broken source must not block the others
            print(f"[decon] {k} FAILED: {type(e).__name__}: {e}", flush=True); man[k] = {"error": str(e)[:300]}
            continue
        man[k]["seconds"] = round(time.time() - t0, 1)
        man[k]["written"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        mp.write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
