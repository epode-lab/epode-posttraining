#!/usr/bin/env python3
"""Judge-selected quality preference pairs (targets WildBench / AlpacaEval / Arena-Hard / MT-Bench style quality).

  build N            -> qp.req.jsonl: N single-turn train-pool prompts (chat / instruction / reading / knowledge / logic +
                        style/format-constraint prompts), 13-gram decontaminated against every ev2 and p0 request
  judge OUT_NAMES..  -> qp.judge.req.jsonl over all candidate files (1-10 quality score, fixed local judge)
  assemble STUDENT   -> pairs_qp_<student>.jsonl: chosen = best-scoring finished teacher reply (score >= 8, <= 900 tokens),
                        rejected = the student's own greedy reply when it scores >= 2 lower (or did not finish)
Candidates: Qwen3-1.7B / Qwen3-4B (non-thinking) and the student, all greedy, max 1024 new tokens.
"""
import glob, json, random, re, sys
from collections import Counter

D = "/opt/epode_data2/qp"
POOL = "/opt/epode_data2/mix/s2_verse/src/train.jsonl"
TEACHERS = ["q17", "q4"]
QP = """You are an expert evaluator of AI assistant replies to real user requests.
USER REQUEST:
<<<
{q}
>>>
AI REPLY:
<<<
{a}
>>>
Score the reply from 1 to 10 for helpfulness, correctness, following every instruction and constraint (format, style,
length, language), clarity and completeness. 1-2 useless or wrong; 3-4 major flaws; 5-6 partly helpful; 7-8 good with minor
issues; 9-10 excellent. Penalize factual errors, ignored constraints, repetition, padding and unfinished text.
Reply with JSON only: {{"score": <1-10>}}"""


def grams(s, n=13):
    w = re.findall(r"\w+", s.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def build(n):
    import os
    os.makedirs(D, exist_ok=True)
    test = set()
    for f in glob.glob("/opt/epode_ev2/requests/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            for m in r.get("messages", []):
                test |= grams(m["content"])
            for u in r.get("user_turns", []):
                test |= grams(u)
    rng = random.Random(20261127)
    want = {"chat": .30, "instruction": .25, "reading": .12, "knowledge": .15, "logic": .08, "constraints": .10}
    pools = {k: [] for k in want}
    for l in open(POOL):
        r = json.loads(l)
        m = r["messages"]
        if m[0]["role"] != "user" or len(m[0]["content"]) > 3000 or len(m[0]["content"]) < 15:
            continue
        k = "constraints" if "constraint" in r["source"] else r.get("category")
        if k in pools:
            pools[k].append(dict(q=m[0]["content"], lang=r.get("language", "en"), src=r["source"], cat=k))
    out, drop = [], 0
    for k, s in want.items():
        rs = pools[k]; rng.shuffle(rs); got = 0
        for r in rs:
            if got >= int(n * s):
                break
            if grams(r["q"]) & test:
                drop += 1; continue
            out.append(r); got += 1
    rng.shuffle(out)
    with open(f"{D}/qp.req.jsonl", "w") as f:
        for i, r in enumerate(out):
            f.write(json.dumps(dict(id=f"qp{i:05d}", messages=[{"role": "user", "content": r["q"]}], max_new=1024, cat=r["cat"], lang=r["lang"]),
                               ensure_ascii=False) + "\n")
    print("QP_BUILD", len(out), "decon_drop", drop, Counter(r["cat"] for r in out), Counter(r["lang"] for r in out))


def clip(s, n):
    return s if len(s) <= n else s[: n - 300] + "\n…[truncated]…\n" + s[-250:]


def judge(names):
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/qp.req.jsonl")}
    import os
    with open(f"{D}/qp.judge{os.environ.get('QP_TAG', '')}.req.jsonl", "w") as f:
        for nm in names:
            for l in open(f"{D}/qp.{nm}.out.jsonl"):
                o = json.loads(l)
                if o["finish"][0] != "stop" or not o["outputs"][0].strip():
                    continue  # unfinished replies are never chosen and are rejected without a judge call
                q = reqs[o["id"]]["messages"][0]["content"]
                f.write(json.dumps(dict(id=f"{nm}|{o['id']}", max_new=24, messages=[{"role": "user", "content": QP.format(q=clip(q, 4000), a=clip(o["outputs"][0], 5000))}]),
                                   ensure_ascii=False) + "\n")


def assemble(student):
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/qp.req.jsonl")}
    sc = {}
    for l in (l for p in sorted(glob.glob(f"{D}/qp.judge*.out.jsonl")) for l in open(p)):
        o = json.loads(l)
        m = re.search(r'"score"\s*:\s*(\d+)', o["outputs"][0])
        if m:
            sc[o["id"]] = int(m.group(1))
    outs = {nm: {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/qp.{nm}.out.jsonl")} for nm in TEACHERS + [student]}
    st = Counter(); pairs = []
    for rid, q in reqs.items():
        best = None
        for nm in TEACHERS:
            o = outs[nm].get(rid)
            s = sc.get(f"{nm}|{rid}")
            if o and s and s >= 8 and o["finish"][0] == "stop" and o["ntok"][0] <= 900 and (best is None or s > best[0] or (s == best[0] and o["ntok"][0] < best[2])):
                best = (s, o["outputs"][0], o["ntok"][0])
        if not best:
            st["no_good_teacher"] += 1; continue
        so = outs[student].get(rid)
        if so is None:
            continue
        ss = sc.get(f"{student}|{rid}", 1 if so["finish"][0] != "stop" else None)
        if ss is None:
            st["student_unscored"] += 1; continue
        if ss > best[0] - 2:
            st["student_close"] += 1; continue
        why = "unfinished" if so["finish"][0] != "stop" else f"quality_{ss}"
        st[why.split("_")[0]] += 1
        pairs.append(dict(id=rid, kind="quality_" + q["cat"], messages=q["messages"], chosen=best[1], rejected=so["outputs"][0]))
    with open(f"/opt/epode_data2/pairs_qp_{student}.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stud = [s for k, s in sc.items() if k.startswith(student + "|")]
    print("QP_PAIRS", student, len(pairs), dict(st), "student_mean_score", round(sum(stud) / max(1, len(stud)), 2),
          {nm: round(sum(s for k, s in sc.items() if k.startswith(nm + "|")) / max(1, sum(1 for k in sc if k.startswith(nm + "|"))), 2) for nm in TEACHERS})


if __name__ == "__main__":
    c = sys.argv[1]
    build(int(sys.argv[2])) if c == "build" else judge(sys.argv[2:]) if c == "judge" else assemble(sys.argv[2])
