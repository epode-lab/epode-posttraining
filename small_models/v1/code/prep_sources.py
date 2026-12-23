"""prep_sources.py OUT_DIR [ROWS_PER_SOURCE] — stream public SFT sources at a pinned revision and normalize them.

Every source is read with datasets streaming (no full download), shuffled with a fixed seed (shard order + 20k buffer),
and written as OUT_DIR/raw/<name>.jsonl in the common schema
    {"id", "source", "revision", "domain", "language", "messages": [{"role", "content"}...], "answer", "meta"}
The resolved commit of every source goes to OUT_DIR/raw/REVISIONS.json; a later run reuses those commits
(pass the same OUT_DIR), so every experiment reads the same data.
"""
import json, os, re, sys, time
from huggingface_hub import HfApi
from datasets import load_dataset

SOURCES = {   # name: (repo, config, split, domain)
    "magpie": ("HuggingFaceTB/smoltalk", "smol-magpie-ultra", "train", "general"),
    "constraints": ("HuggingFaceTB/smoltalk", "smol-constraints", "train", "constraints"),
    "rewrite": ("HuggingFaceTB/smoltalk", "smol-rewrite", "train", "rewrite"),
    "summarize": ("HuggingFaceTB/smoltalk", "smol-summarize", "train", "summarize"),
    "dolci": ("allenai/Dolci-Instruct-SFT", None, "train", "general"),
    "omi2": ("nvidia/OpenMathInstruct-2", None, "train_1M", "math"),
    "numina": ("AI-MO/NuminaMath-CoT", None, "train", "math"),
    "magicoder": ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", "code"),
    "infinity_zh": ("BAAI/Infinity-Instruct", "7M", "train", "chinese"),
    "ultrafeedback": ("HuggingFaceH4/ultrafeedback_binarized", None, "train_prefs", "preference"),
    "gsm8k_train": ("openai/gsm8k", "main", "train", "math"),
    "tulu_if": ("allenai/tulu-3-sft-personas-instruction-following", None, "train", "constraints"),
    "smoltalk_zh": ("opencsg/smoltalk-chinese", None, "train", "general"),
    "alpaca_zh": ("llamafactory/alpaca_gpt4_zh", None, "train", "general"),
}
GATED_OK = set(os.environ.get("GATED_OK", "").split(","))   # gated sources only after their terms were accepted
CJK = re.compile(r"[\u4e00-\u9fff]")


def norm_msgs(msgs, rk="role", ck="content", rmap=None):
    rmap = rmap or {}
    out = []
    for m in msgs:
        r = rmap.get(m[rk], m[rk])
        if r not in ("system", "user", "assistant"):
            return None
        out.append({"role": r, "content": m[ck]})
    return out


def convert(name, r):
    """-> (messages, answer, language, meta) or None."""
    if name in ("smoltalk_zh", "alpaca_zh"):
        if "messages" in r:
            m = norm_msgs(r["messages"])
        elif "conversations" in r:
            cv = r["conversations"]
            if cv and "role" in cv[0]:
                m = norm_msgs(cv, "role", "content", {"human": "user", "gpt": "assistant"})
            else:
                m = norm_msgs(cv, "from", "value", {"human": "user", "gpt": "assistant", "system": "system"})
        else:
            q = (r.get("instruction") or "") + (("\n\n" + r["input"]) if r.get("input") else "")
            m = [{"role": "user", "content": q}, {"role": "assistant", "content": r.get("output") or ""}]
        if not m:
            return None
        text = "".join(x["content"] for x in m if x["role"] == "user")
        if len(CJK.findall(text)) < 0.2 * max(1, len(text.replace(" ", ""))):
            return None
        return (m, None, "zh", {})
    if name == "gsm8k_train":                                   # benchmark train splits (train split only, decontaminated)
        sol, ans = r["answer"].split("####")
        sol = re.sub(r"<<[^>]*>>", "", sol).strip()
        return ([{"role": "user", "content": r["question"]}, {"role": "assistant", "content": sol + f"\n\nThe answer is $\\boxed{{{ans.strip()}}}$."}],
                ans.strip(), "en", {})
    if name in ("magpie", "constraints", "rewrite", "summarize", "dolci", "tulu_if"):
        m = norm_msgs(r["messages"])
        meta = {k: r[k] for k in ("quality", "difficulty", "category", "reward_model_score", "source_dataset", "domain") if k in r}
        return (m, None, "en", meta) if m else None
    if name == "omi2":
        return ([{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["generated_solution"]}],
                r["expected_answer"], "en", {"problem_source": r.get("problem_source")})
    if name == "numina":
        return ([{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["solution"]}],
                None, "en", {"numina_source": r.get("source")})
    if name == "magicoder":
        return ([{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["solution"]}],
                None, "en", {"lang": r.get("lang")})
    if name == "infinity_zh":
        conv = r.get("conversations") or []
        m = norm_msgs(conv, "from", "value", {"human": "user", "gpt": "assistant", "system": "system"})
        if not m:
            return None
        text = "".join(x["content"] for x in m)
        if len(CJK.findall(text)) < 0.3 * max(1, len(text.replace(" ", ""))):
            return None                                              # keep Chinese-dominant conversations only
        return (m, None, "zh", {"label": r.get("label"), "langdetect": r.get("langdetect")})
    if name == "ultrafeedback":
        return (norm_msgs(r["chosen"]), None, "en",
                {"rejected": norm_msgs(r["rejected"]), "score_chosen": r["score_chosen"], "score_rejected": r["score_rejected"],
                 "prompt": r["prompt"]})
    raise KeyError(name)


def main(out, n):
    raw = os.path.join(out, "raw"); os.makedirs(raw, exist_ok=True)
    revf = os.path.join(raw, "REVISIONS.json")
    revs = json.load(open(revf)) if os.path.exists(revf) else {}
    api = HfApi()
    for name, (repo, cfg, split, domain) in SOURCES.items():
        path = os.path.join(raw, f"{name}.jsonl")
        if os.path.exists(path) and sum(1 for _ in open(path)) >= n:
            print("have", name, flush=True); continue
        try:
            rev = revs.get(repo) or api.dataset_info(repo).sha
            if api.dataset_info(repo, revision=rev).gated and name not in GATED_OK:
                print("skip gated", name, flush=True); continue
        except Exception as e:
            print("skip", name, repr(e)[:150], flush=True); continue
        revs[repo] = rev; json.dump(revs, open(revf, "w"), indent=1)
        t0 = time.time()
        ds = load_dataset(repo, cfg, split=split, revision=rev, streaming=True).shuffle(seed=1219, buffer_size=20000)
        k = seen = 0
        with open(path + ".tmp", "w") as f:
            for r in ds:
                seen += 1
                if seen == 1:
                    print(name, "columns", list(r.keys()), flush=True)
                c = convert(name, r)
                if c is None or not c[0]:
                    continue
                msgs, ans, lang, meta = c
                f.write(json.dumps(dict(id=f"{name}_{k:07d}", source=repo + (f":{cfg}" if cfg else ""), revision=rev,
                                        domain=domain, language=lang, messages=msgs, answer=ans, meta=meta),
                                   ensure_ascii=False) + "\n")
                k += 1
                if k >= n or seen >= 40 * n:
                    break
        os.replace(path + ".tmp", path)
        print(f"{name}: wrote {k} of {seen} read, {time.time() - t0:.0f} s, rev {rev[:10]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30000)
