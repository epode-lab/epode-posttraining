#!/usr/bin/env python3
"""Verified math + code data, two styles:
  think : long-form reasoning by Qwen3-30B-A3B-Thinking-2507 (Canto Reasoning), whole dialogue <= 3500 Canto tokens
  chat  : concise step-by-step by Qwen3-30B-A3B-Instruct-2507 (all chat models)
Math is kept only if the final \\boxed answer matches the reference (math_verify); code only if the extracted solution
passes the KodCode unit tests in the sandbox. Sources: train-pool math with checked source answers, MATH train split,
KodCode-V1 (benchmark_similarity < 0.7). ev2 13-gram decontamination is applied again at pack time.
usage: rgen.py build | assemble STYLE
"""
import glob, json, random, re, sys
import pandas as pd

sys.path.insert(0, "/opt/epode_ev2/code/ev2")
sys.path.insert(0, "/opt/epode_data2/code/data2")
D = "/opt/epode_data2"
SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
MATH_SUFFIX = {"en": "\nPlease reason step by step, and put your final answer within \\boxed{}.",
               "zh": "\n请逐步推理，并把最终答案写在 \\boxed{} 中。"}
CODE_SYS = ("You are an expert Python programmer. Write a correct, efficient solution. Put the complete solution (imports, the "
            "required function) in one ```python code block, followed by a brief explanation.")
CHAT_SYS = ("You are a helpful, accurate assistant. Solve problems step by step but concisely: no filler, no repetition. "
            "Check your result before answering.")


def boxed(s):
    from tasks import boxed as b
    return b(s)


def build(n_math=24000, n_code=12000, seed=20261127):
    rng = random.Random(seed)
    rows = []
    # MATH train split
    for f in glob.glob("/opt/epode_evaldata/hendrycks_math/*/train-*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            ref = boxed(r.solution)
            if ref:
                rows.append(dict(kind="math", lang="en", q=r.problem, ref=ref, src="MATH_train:" + str(r.type), level=str(r.level)))
    # train-pool math whose source answers were reference-checked
    feat = pd.read_parquet(f"{D}/features.parquet")
    tags = pd.read_parquet(f"{D}/tags.parquet")
    df = feat.merge(tags, on="off")
    df = df[(df.c == "math") & (df.q >= 4) & (df.d >= 2) & (df.boxed == 1) & (df.n_asst == 1) & df.vlevel.str.contains("source") & (df.u0_chars < 1500)]
    df = df.sample(n=min(len(df), n_math), random_state=seed)
    with open(SRC, "rb") as fh:
        for r in df.itertuples():
            fh.seek(r.off); d = json.loads(fh.readline())
            ref = boxed([m["content"] for m in d["messages"] if m["role"] == "assistant"][0])
            if ref:
                rows.append(dict(kind="math", lang="zh" if r.lang == "zh" else "en", q=d["messages"][0]["content"], ref=ref, src=d["source"], level=str(r.d)))
    rng.shuffle(rows)
    rows = rows[:n_math]
    # KodCode with unit tests
    kc = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/opt/epode_evaldata/KodCode-V1/data/*.parquet"))])
    kc = kc[(kc.benchmark_similarity.astype(float) < 0.7) & (kc.test.str.len() < 6000)]
    per = n_code // 3
    for diff in ("easy", "medium", "hard"):
        sub = kc[kc.gpt_difficulty == diff].sample(n=min(per, (kc.gpt_difficulty == diff).sum()), random_state=seed)
        for r in sub.itertuples():
            info = list(r.test_info)[0] if len(r.test_info) else {}
            sig = info.get("function_declaration", "") if isinstance(info, dict) else ""
            q = r.question + (f"\n\nUse this function signature: `{sig.strip()}`" if sig else "")
            rows.append(dict(kind="code", lang="en", q=q, test=r.test, src="KodCode:" + r.subset, level=diff))
    out_t, out_c = open(f"{D}/rgen_think.req.jsonl", "w"), open(f"{D}/rgen_chat.req.jsonl", "w")
    for i, r in enumerate(rows):
        rid = f"r{i:06d}"
        user = r["q"] + (MATH_SUFFIX[r["lang"]] if r["kind"] == "math" else "")
        meta = {k: r[k] for k in ("kind", "lang", "ref", "test", "src", "level") if k in r}
        out_t.write(json.dumps(dict(id=rid, max_new=3400, messages=[{"role": "user", "content": user}], **meta), ensure_ascii=False) + "\n")
        sysm = CODE_SYS if r["kind"] == "code" else CHAT_SYS
        out_c.write(json.dumps(dict(id=rid, max_new=1536, messages=[{"role": "system", "content": sysm}, {"role": "user", "content": user}],
                                    user=user, **meta), ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), Counter((r["kind"], r["lang"]) for r in rows))


def code_ok(answer, test):
    from tasks import run_program, extract_code, GUARD
    code = extract_code(answer)
    test = "\n".join(l for l in test.splitlines() if not re.match(r"\s*(from solution import|import solution)", l))
    runner = ("\n\nimport inspect as _ins\n_fs=[v for k,v in list(globals().items()) if k.startswith('test_') and callable(v)]\n"
              "assert _fs\nfor _f in _fs:\n    if not _ins.signature(_f).parameters:\n        _f()\n")
    ok, _ = run_program("import math\n" + GUARD + "\n" + code + "\n\n" + test + runner, timeout=20)
    return ok


def assemble(style):
    import tiktoken
    from math_verify import parse, verify
    from tasks import rep_abnormal
    from concurrent.futures import ThreadPoolExecutor
    enc = tiktoken.get_encoding("cl100k_base").encode_ordinary
    import os
    rf = f"{D}/rgen_{style}.req.full.jsonl" if os.path.exists(f"{D}/rgen_{style}.req.full.jsonl") else f"{D}/rgen_{style}.req.jsonl"
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(rf)}
    outs = []
    for l in open(f"{D}/rgen_{style}.out.jsonl"):  # may still be growing: skip an incomplete last line
        try:
            outs.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    from collections import Counter
    st = Counter(); keep = []
    code_jobs = []
    for o in outs:
        q = reqs[o["id"]]; a = o["outputs"][0]
        if o["finish"][0] != "stop" or not a.strip() or rep_abnormal(a.split("</think>")[-1]):
            st[q["kind"] + ":bad_finish"] += 1; continue
        if style == "think":
            if "</think>" not in a:
                st[q["kind"] + ":no_think_close"] += 1; continue
            think, ans = a.split("</think>", 1)
            a = "<think>\n" + think.replace("<think>", "").strip() + "\n</think>\n\n" + ans.strip()
            user = q["messages"][0]["content"]
            if len(enc(user)) + len(enc(a)) > 3500:
                st[q["kind"] + ":too_long"] += 1; continue
        else:
            user = q["user"]
            ans = a
        if q["kind"] == "math":
            try:
                ok = bool(verify(parse("$" + q["ref"] + "$"), parse(ans)))
            except Exception:
                ok = False
            st["math:" + ("ok" if ok else "wrong")] += 1
            if ok:
                keep.append((q, user, a))
        else:
            code_jobs.append((q, user, a, ans))
    with ThreadPoolExecutor(10) as ex:
        res = list(ex.map(lambda j: code_ok(j[3], j[0]["test"]), code_jobs))
    for (q, user, a, _), ok in zip(code_jobs, res):
        st["code:" + ("ok" if ok else "fail")] += 1
        if ok:
            keep.append((q, user, a))
    with open(f"{D}/rgen_{style}_verified.jsonl", "w") as f:
        for q, user, a in keep:
            f.write(json.dumps(dict(id=f"rg{style}_{q['id']}", source=f"teacher_{style}_verified_v1:{q['src']}", category=q["kind"],
                                    language=q["lang"], messages=[{"role": "user", "content": user}, {"role": "assistant", "content": a}]),
                               ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(st.items())), ensure_ascii=False), len(keep))


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else assemble(sys.argv[2])
