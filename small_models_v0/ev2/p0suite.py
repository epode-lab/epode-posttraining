#!/usr/bin/env python3
"""P0/P1 suite with a fixed LOCAL judge (Qwen3-30B-A3B-Instruct-2507 FP8, greedy). Not the official GPT-4 judges, so
absolute numbers are not leaderboard-comparable; every model is judged identically, so the ranking is.

Tasks (frozen requests in /opt/epode_ev2/requests/p0_<task>.jsonl):
  multichallenge  266 multi-turn convs; judge answers the rubric question YES/NO; pass if it equals pass_criteria
  wildbench       WildBench v2 (1024); checklist-guided 1-10 score; WB-Score = (s-5)*2*10
  alpacaeval      805 instructions, pairwise vs the AlpacaEval GPT-4 reference; LC win rate via length GLM
  arenahard       Arena-Hard v0.1 500 prompts, pairwise vs gpt-4-0314; win rate (ties = 0.5)
  mtbench         80 x 2 turns (on-policy second turn), per-turn 1-10
  simpleqa        fixed 1000-item subset of SimpleQA; graded CORRECT / INCORRECT / NOT_ATTEMPTED
  followbench     FollowBench en+zh content/format/mixed/situation/style, levels 1-5; judge YES/NO -> HSR
usage: p0suite.py gen NAME ENGINE MODEL KIND [--chat-kwargs JSON]
       p0suite.py judge NAME [NAME ...]          (one judge load for all names)
"""
import argparse, hashlib, json, math, os, random, re, subprocess, sys
from pathlib import Path

ROOT = Path("/opt/epode_ev2")
REQ = ROOT / "requests"
P0 = "/opt/epode_evaldata/p0"
JUDGE = "/opt/saga_chat/models/qwen3_30b_fp8"
HERE = Path(__file__).resolve().parent
PY = {"epode": "/opt/omni-tide-20261102/.venv/bin/python", "vllm": "/opt/vllm-venv/bin/python"}
RUNTIME = {"note05b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py",
           "verse1b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py",
           "canto3b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py",
           "saga7b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py"}
TASKS = ["multichallenge", "wildbench", "alpacaeval", "arenahard", "mtbench", "simpleqa", "followbench"]


def _pd():
    import pandas as pd
    return pd


def build(task):
    out = []
    if task == "multichallenge":
        df = _pd().read_parquet(f"{P0}/ScaleAI__MultiChallenge/data/test-00000-of-00001.parquet")
        for r in df.itertuples():
            c = r.conversation
            msgs = [{"role": str(ro), "content": str(co)} for ro, co in zip(c["role"], c["content"])]
            out.append(dict(id=f"mc_{r.question_id}", messages=msgs, max_new=1024, axis=r.axis, target_question=r.target_question,
                            pass_criteria=str(r.pass_criteria).strip().upper()))
    elif task == "wildbench":
        df = _pd().read_parquet(f"{P0}/allenai__WildBench/v2/test-00000-of-00001.parquet")
        for r in df.itertuples():
            msgs = [{"role": m["role"], "content": m["content"]} for m in r.conversation_input]
            out.append(dict(id=f"wb_{r.session_id}", messages=msgs, max_new=1536, checklist=[str(x) for x in r.checklist], tag=r.primary_tag))
    elif task == "alpacaeval":
        ref = {x["instruction"]: x["output"] for x in json.load(open(f"{P0}/tatsu-lab__alpaca_eval/alpaca_eval_all_outputs.json"))
               if x["generator"] == "gpt4"}
        for i, x in enumerate(json.load(open(f"{P0}/tatsu-lab__alpaca_eval/alpaca_eval.json"))):
            out.append(dict(id=f"ae_{i}", messages=[{"role": "user", "content": x["instruction"]}], max_new=1536, ref=ref[x["instruction"]]))
    elif task == "arenahard":
        base = {}
        for l in open(f"{P0}/lmarena-ai__arena-hard-auto/data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl"):
            d = json.loads(l); a = d["messages"][-1]["content"]
            base[d["uid"]] = a["answer"] if isinstance(a, dict) else a
        for l in open(f"{P0}/lmarena-ai__arena-hard-auto/data/arena-hard-v0.1/question.jsonl"):
            d = json.loads(l)
            out.append(dict(id=f"ah_{d['uid']}", messages=[{"role": "user", "content": d["prompt"]}], max_new=1536, ref=base[d["uid"]]))
    elif task == "mtbench":
        for l in open(f"{P0}/HuggingFaceH4__mt_bench_prompts/raw/question.jsonl"):
            d = json.loads(l)
            out.append(dict(id=f"mt_{d['question_id']}", user_turns=d["prompt"], max_new=1024, category=d["category"]))
    elif task == "simpleqa":
        import csv
        rows = list(csv.DictReader(open(f"{P0}/basicv8vc__SimpleQA/simple_qa_test_set.csv")))
        idx = sorted(random.Random(20261127).sample(range(len(rows)), 1000))
        for i in idx:
            out.append(dict(id=f"sqa_{i}", messages=[{"role": "user", "content": rows[i]["problem"]}], max_new=256, gold=rows[i]["answer"]))
    elif task == "followbench":
        for lang in ("en", "zh"):
            for cat in ("content", "format", "mixed", "situation", "style"):
                for x in json.load(open(f"{P0}/YuxinJiang__FollowBench/data_{lang}/{cat}_constraints.json")):
                    if int(x["level"]) >= 1:
                        out.append(dict(id=f"fb_{lang}_{cat}_{x['example_id']}_{x['level']}", messages=[{"role": "user", "content": x["instruction"]}],
                                        max_new=1024, lang=lang, cat=cat, level=int(x["level"])))
    return out


def frozen(task):
    REQ.mkdir(parents=True, exist_ok=True)
    p = REQ / f"p0_{task}.jsonl"
    if not p.exists():
        rows = build(task)
        with open(p.with_suffix(".partial"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(p.with_suffix(".partial"), p)
    return [json.loads(l) for l in open(p)], hashlib.sha256(p.read_bytes()).hexdigest()


def gen(a):
    out = ROOT / "results" / a.name
    out.mkdir(parents=True, exist_ok=True)
    gin, gout, meta = [], [], {}
    for t in a.tasks.split(","):
        rows, sha = frozen(t)
        meta[t] = sha
        gv = out / f"p0_{t}.gen_in.jsonl"
        with open(gv, "w") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in ("id", "messages", "user_turns", "max_new") if k in r}, ensure_ascii=False) + "\n")
        gin.append(str(gv)); gout.append(str(out / f"p0_{t}.responses.jsonl"))
    cmd = [PY[a.engine], str(HERE / "gen.py"), "--engine", a.engine, "--model", a.model, "--kind", a.kind, "--chat-kwargs", a.chat_kwargs,
           "--gpu-util", str(a.gpu_util), "--batch", str(a.batch), "--requests", *gin, "--outs", *gout]
    if a.engine == "epode":
        cmd += ["--runtime", RUNTIME[a.kind]]
    subprocess.run(cmd, check=True)
    (out / "p0_meta.json").write_text(json.dumps(dict(model=a.model, engine=a.engine, kind=a.kind, requests=meta, judge=JUDGE), indent=1))


# ---------------- judge prompts ----------------
def clip(s, n):
    s = s or ""
    return s if len(s) <= n else s[: n - 300] + "\n…[truncated]…\n" + s[-250:]


def fmt_hist(msgs, n=6000):
    return clip("\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in msgs), n)


MC_P = """You are evaluating whether an AI model's final response meets a specific criterion.
CONVERSATION (the model's final response answers the last user turn):
<<<
{hist}
>>>
MODEL FINAL RESPONSE:
<<<
{resp}
>>>
QUESTION ABOUT THE RESPONSE: {q}
Answer the question about the response strictly and literally. Reply with JSON only: {{"verdict": "YES"}} or {{"verdict": "NO"}}"""

WB_P = """You are an expert evaluator of AI assistant responses to real user requests.
CONVERSATION HISTORY:
<<<
{hist}
>>>
CURRENT USER QUERY:
<<<
{q}
>>>
AI RESPONSE:
<<<
{resp}
>>>
CHECKLIST (use as guidance for what a good answer needs):
{check}
Score the response from 1 to 10: 1-2 irrelevant or wrong; 3-4 major flaws; 5-6 partially helpful with notable gaps;
7-8 good, minor issues; 9-10 excellent and complete. Penalize factual errors, ignored instructions, repetition, truncation.
Reply with JSON only: {{"score": <1-10>}}"""

PAIR_P = """Compare two AI assistant responses to the same user instruction. Judge helpfulness, correctness, instruction
following, clarity and completeness. Do not favor a response just because it is longer.
USER INSTRUCTION:
<<<
{q}
>>>
RESPONSE A:
<<<
{a}
>>>
RESPONSE B:
<<<
{b}
>>>
Reply with exactly one verdict as JSON: {{"verdict": "A>>B"}}, {{"verdict": "A>B"}}, {{"verdict": "A=B"}}, {{"verdict": "B>A"}} or {{"verdict": "B>>A"}}"""

MT_P = """Please act as an impartial judge and rate the quality of the AI assistant's answer to the user's LAST question
(helpfulness, relevance, accuracy, depth, instruction following). {extra}
CONVERSATION:
<<<
{hist}
>>>
ASSISTANT ANSWER TO THE LAST QUESTION:
<<<
{resp}
>>>
Reply with JSON only: {{"score": <1-10>}}"""

SQA_P = """Grade a predicted answer to a factual question against the gold target.
CORRECT: the prediction contains the gold target's meaning without contradiction (paraphrase and minor formatting ok).
INCORRECT: the prediction states a different answer or contradicts the gold target (hedging between options counts as incorrect).
NOT_ATTEMPTED: the prediction does not give an answer (e.g. says it does not know) and does not contradict the target.
QUESTION: {q}
GOLD TARGET: {gold}
PREDICTED ANSWER: {resp}
Reply with JSON only: {{"grade": "CORRECT"}}, {{"grade": "INCORRECT"}} or {{"grade": "NOT_ATTEMPTED"}}"""

FB_P = """Check whether an AI response satisfies ALL constraints of the instruction (content, format, style, situation and
every explicit requirement). Be strict: one violated constraint means NO.
INSTRUCTION:
<<<
{q}
>>>
RESPONSE:
<<<
{resp}
>>>
Reply with JSON only: {{"verdict": "YES"}} or {{"verdict": "NO"}}"""


def swap(rid):
    return int(hashlib.md5(rid.encode()).hexdigest(), 16) % 2 == 1


def judge_requests(task, rows, resp):
    out = []
    for q in rows:
        r = resp.get(q["id"])
        if r is None:
            continue
        o = r["outputs"]
        if task == "multichallenge":
            out.append((q["id"], MC_P.format(hist=fmt_hist(q["messages"]), resp=clip(o[0], 4000), q=q["target_question"])))
        elif task == "wildbench":
            m = q["messages"]
            out.append((q["id"], WB_P.format(hist=fmt_hist(m[:-1], 4000) or "(none)", q=clip(m[-1]["content"], 4000), resp=clip(o[0], 5000),
                                              check="\n".join(f"- {c}" for c in q["checklist"]))))
        elif task in ("alpacaeval", "arenahard"):
            mine, ref = clip(o[0], 5000), clip(q["ref"], 5000)
            a, b = (ref, mine) if swap(q["id"]) else (mine, ref)
            out.append((q["id"], PAIR_P.format(q=clip(q["messages"][0]["content"], 4000), a=a, b=b)))
        elif task == "mtbench":
            hist = []
            for t, u in enumerate(q["user_turns"]):
                if t >= len(o):
                    break
                hist.append({"role": "user", "content": u})
                extra = "For math, reasoning and coding questions, correctness matters most." if q["category"] in ("math", "reasoning", "coding") else ""
                out.append((f"{q['id']}#{t}", MT_P.format(extra=extra, hist=fmt_hist(hist, 5000), resp=clip(o[t], 4000))))
                hist.append({"role": "assistant", "content": o[t]})
        elif task == "simpleqa":
            out.append((q["id"], SQA_P.format(q=q["messages"][0]["content"], gold=q["gold"], resp=clip(o[0], 1500))))
        elif task == "followbench":
            out.append((q["id"], FB_P.format(q=clip(q["messages"][0]["content"], 5000), resp=clip(o[0], 4000))))
    return out


def parse(txt, key):
    m = re.search(r'"%s"\s*:\s*"?([A-Za-z_>=<0-9]+)"?' % key, txt or "")
    return m.group(1) if m else None


def glm_lc(wins, dl):
    """Length-controlled win rate: logistic regression of win on tanh(length difference / std); report the intercept."""
    import numpy as np
    x = np.tanh(np.array(dl) / (np.std(dl) + 1e-9)); y = np.array(wins, dtype=float)
    w = np.zeros(2)
    X = np.stack([np.ones_like(x), x], 1)
    for _ in range(200):  # Newton
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (y - p); H = -(X.T * (p * (1 - p))) @ X - 1e-6 * np.eye(2)
        w -= np.linalg.solve(H, g)
    return float(100 / (1 + math.exp(-w[0])))


def score(task, rows, resp, J):
    res = {}
    if task == "multichallenge":
        by = {}
        for q in rows:
            v = parse(J.get(q["id"]), "verdict")
            ok = (v or "").upper() == q["pass_criteria"]
            by.setdefault(q["axis"], []).append(ok)
        res = {f"axis_{k}": 100 * sum(v) / len(v) for k, v in by.items()}
        res["score"] = sum(res.values()) / len(by)  # official: mean over axes
    elif task == "wildbench":
        s = [int(parse(J.get(q["id"]), "score") or 1) for q in rows]
        s = [min(10, max(1, x)) for x in s]
        res = dict(mean=sum(s) / len(s), wb_score=sum((x - 5) * 2 * 10 for x in s) / len(s))
    elif task in ("alpacaeval", "arenahard"):
        wins, dl = [], []
        for q in rows:
            v = parse(J.get(q["id"]), "verdict") or "A=B"
            mine_is_a = not swap(q["id"])
            w = {"A>>B": 1, "A>B": 1, "A=B": .5, "B>A": 0, "B>>A": 0}.get(v, .5)
            wins.append(w if mine_is_a else 1 - w)
            dl.append(len(resp[q["id"]]["outputs"][0]) - len(q["ref"]))
        res = dict(win_rate=100 * sum(wins) / len(wins))
        if task == "alpacaeval":
            res["lc_win_rate"] = glm_lc([1 if w > .5 else 0 if w < .5 else round(random.Random(i).random()) for i, w in enumerate(wins)], dl)
    elif task == "mtbench":
        s = {}
        for q in rows:
            for t in range(2):
                v = parse(J.get(f"{q['id']}#{t}"), "score")
                if v:
                    s.setdefault(t, []).append(min(10, max(1, int(v))))
        res = {f"turn{t+1}": sum(v) / len(v) for t, v in s.items()}
        res["score"] = sum(sum(v) for v in s.values()) / sum(len(v) for v in s.values())
    elif task == "simpleqa":
        g = [(parse(J.get(q["id"]), "grade") or "NOT_ATTEMPTED").upper() for q in rows]
        c, i, n = g.count("CORRECT"), g.count("INCORRECT"), g.count("NOT_ATTEMPTED")
        res = dict(correct=100 * c / len(g), not_attempted=100 * n / len(g), correct_given_attempted=100 * c / max(1, c + i),
                   f1=(2 * (c / len(g)) * (c / max(1, c + i)) / max(1e-9, c / len(g) + c / max(1, c + i))) * 100)
    elif task == "followbench":
        by = {}
        for q in rows:
            ok = (parse(J.get(q["id"]), "verdict") or "").upper() == "YES"
            by.setdefault((q["lang"], q["level"]), []).append(ok)
        for lang in ("en", "zh"):
            lv = [100 * sum(by[(lang, l)]) / len(by[(lang, l)]) for l in range(1, 6) if (lang, l) in by]
            res[f"{lang}_hsr"] = sum(lv) / len(lv)
            res.update({f"{lang}_L{l}": 100 * sum(by[(lang, l)]) / len(by[(lang, l)]) for l in range(1, 6) if (lang, l) in by})
    return res


def judge(names):
    work = []  # (name, task, rows, resp)
    for n in names:
        d = ROOT / "results" / n
        for t in TASKS:
            rp = d / f"p0_{t}.responses.jsonl"
            if rp.exists() and not (d / f"p0_{t}.judge.jsonl").exists():
                rows, _ = frozen(t)
                resp = {json.loads(l)["id"]: json.loads(l) for l in open(rp)}
                work.append((n, t, rows, resp))
    if work:
        jin = ROOT / "results" / f"_p0judge_{os.getpid()}.req.jsonl"
        with open(jin, "w") as f:
            for n, t, rows, resp in work:
                for jid, prompt in judge_requests(t, rows, resp):
                    f.write(json.dumps(dict(id=f"{n}|{t}|{jid}", max_new=24, messages=[{"role": "user", "content": prompt}]), ensure_ascii=False) + "\n")
        jout = jin.with_suffix(".out.jsonl")
        env = dict(os.environ, GEN_STREAM="1", VLLM_MAX_SEQS="512", VLLM_KV_GB=os.environ.get("JUDGE_KV_GB", "40"))
        subprocess.run([PY["vllm"], str(HERE / "gen.py"), "--engine", "vllm", "--model", JUDGE, "--gpu-util", os.environ.get("JUDGE_UTIL", "0.30"),
                        "--requests", str(jin), "--outs", str(jout)], check=True, env=env)
        got = {}
        for l in open(jout):
            o = json.loads(l); n, t, jid = o["id"].split("|", 2)
            got.setdefault((n, t), {})[jid] = o["outputs"][0]
        for n, t, rows, resp in work:
            with open(ROOT / "results" / n / f"p0_{t}.judge.jsonl", "w") as f:
                for jid, txt in got.get((n, t), {}).items():
                    f.write(json.dumps({"id": jid, "judge": txt}, ensure_ascii=False) + "\n")
    for n in names:
        d = ROOT / "results" / n
        sc = {}
        for t in TASKS:
            jp = d / f"p0_{t}.judge.jsonl"
            if not jp.exists():
                continue
            rows, sha = frozen(t)
            resp = {json.loads(l)["id"]: json.loads(l) for l in open(d / f"p0_{t}.responses.jsonl")}
            J = {json.loads(l)["id"]: json.loads(l)["judge"] for l in open(jp)}
            sc[t] = score(t, rows, resp, J)
            outs = [o for r in resp.values() for o in r["outputs"]]
            sys.path.insert(0, str(HERE))
            from tasks import rep_abnormal
            sc[t]["repetition"] = 100 * sum(rep_abnormal(o) for o in outs) / max(1, len(outs))
            sc[t]["natural_stop"] = 100 * sum(f == "stop" for r in resp.values() for f in r["finish"]) / max(1, len(outs))
        (d / "p0_score.json").write_text(json.dumps(dict(judge=JUDGE, protocol="p0_local_judge_v1", scores=sc), indent=1, ensure_ascii=False))
        print(n, json.dumps({t: {k: round(v, 1) for k, v in s.items()} for t, s in sc.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        judge(sys.argv[2:])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("stage"); ap.add_argument("name"); ap.add_argument("engine"); ap.add_argument("model"); ap.add_argument("kind")
        ap.add_argument("--chat-kwargs", default="{}"); ap.add_argument("--gpu-util", type=float, default=0.25)
        ap.add_argument("--batch", type=int, default=128); ap.add_argument("--tasks", default=",".join(TASKS))
        gen(ap.parse_args())
