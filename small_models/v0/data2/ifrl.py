#!/usr/bin/env python3
"""IFEval-first track for Note: on-policy preference rounds with verifiable rewards (rejection-sampling preference
optimisation; a light stand-in for RL with a checker reward).

  build NAME N K SEED   -> N new constraint requests (train-pool base requests not used by ifgen.req.jsonl, constraints from
                           the IFEval registry phrasing), each repeated K times for sampling; single-turn (the IFEval format). Five constraint types are held out of every round (HELD_OUT) so the evaluation can show
                           whether gains carry over to constraint types this stage never rewarded.
  assemble NAME         -> per prompt reward = constraint check passed AND natural stop AND no
                           repetition. Prompts where some samples pass and some fail give one pair: chosen = a passing
                           sample (the one closest to the passing samples' median length, so length is not the signal),
                           rejected = a failing one (constraint failures first). Prompts where all pass or all fail give none.
  rescue NAME           -> prompts where every sample failed -> pairs_NAME.teacher_in.jsonl (one greedy answer each from the local
                           Qwen3-30B-A3B-Instruct teacher); assemble then adds, for those prompts, teacher-passes-check vs
                           student-fails pairs (rejected = the failing sample closest in length to the teacher reply).
Round 5+ options (env): IFRL_ADAPT=PREV_ROUND weights constraint types by their failure rate in that round's samples
(adaptive curriculum); IFRL_MAXNEW (default 1024) caps sample length.
No IFEval / Multi-IF test prompt is used: base requests come from the training pool and constraints are newly sampled.
"""
import json, os, random, re, sys
from collections import Counter

sys.path.insert(0, "/opt/epode_ev2/code/ev2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifgen  # noqa: E402
from antirep import soft_rep  # noqa: E402

D = "/opt/epode_data2"
HELD_OUT = {"startend:quotation", "detectable_content:postscript", "keywords:letter_frequency", "change_case:english_capital",
            "detectable_format:title"}


def build(name, n, k, seed):
    rng = random.Random(seed)
    if not os.environ.get("IFRL_ALL"):  # IFRL_ALL=1 (round 4+): all types, after rounds 1-3 showed the held-out types improve too
        ifgen.EN_IDS[:] = [c for c in ifgen.EN_IDS if c not in HELD_OUT]
        ifgen.ZH_IDS[:] = [c for c in ifgen.ZH_IDS if c not in HELD_OUT]
    if os.environ.get("IFRL_ALL") and "language:response_language" not in ifgen.EN_IDS:
        ifgen.EN_IDS.append("language:response_language")
    prev = os.environ.get("IFRL_ADAPT")
    if prev:  # adaptive curriculum: each type's share ~ its failure rate in the previous round (floor 0.15)
        fail = type_fail_rates(prev)
        for pool in (ifgen.EN_IDS, ifgen.ZH_IDS):
            base = list(dict.fromkeys(pool))
            pool[:] = [c for c in base for _ in range(max(1, round(10 * max(0.15, fail.get(c, 0.5)))))]
        print("IFRL_ADAPT", prev, json.dumps({k: round(v, 2) for k, v in sorted(fail.items(), key=lambda t: -t[1])}))
    used = {json.loads(l)["base"] for l in open(f"{D}/ifgen.req.jsonl")}
    for fn in os.listdir(D):  # bases of earlier rounds of this track
        if fn.startswith("pairs_ifrl") and fn.endswith(".prompts.jsonl"):
            used |= {json.loads(l)["base"] for l in open(f"{D}/{fn}")}
    if os.environ.get("IFRL_REUSE"):  # base requests may repeat (the unused pool is nearly exhausted); constraints are new
        used = set()
    bases = [b for b in ifgen.base_prompts(int(n * 5), seed) if b[1] not in used][:n]
    reqs = []
    for i, (lang, u, off) in enumerate(bases):
        multi = False  # single-turn only: IFEval first
        kk = 3 if multi else rng.choice([1, 1, 2, 2, 3])
        ids = ifgen.pick_ids(lang, kk, rng)
        if len(ids) < kk:
            continue
        cons = [ifgen.make_constraint(c, lang, u, rng) for c in ids]
        if multi:
            turns = [u + "\n\n" + cons[0]["text"], cons[1]["text"], cons[2]["text"]]
            groups = [cons[:1], cons[:2], cons[:3]]
        else:
            turns = [u + ("\n\n" if rng.random() < .5 else " ") + " ".join(c["text"] for c in cons)]
            groups = [cons]
        reqs.append(dict(id=f"rl{i:06d}", lang=lang, base=u, user_turns=turns,
                         checks=[[dict(id=c["id"], kwargs=c["kwargs"]) for c in g] for g in groups]))
    with open(f"{D}/pairs_{name}.prompts.jsonl", "w") as f, open(f"{D}/pairs_{name}.gen_in.jsonl", "w") as g:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            msgs = []
            for t, u in enumerate(r["user_turns"][:-1]):
                msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": PLACE[r["lang"]]}]
            msgs.append({"role": "user", "content": r["user_turns"][-1]})
            for j in range(k):
                mx = int(os.environ.get("IFRL_MAXNEW", "1024"))
                if long_need(r["checks"][-1]) > 1200:
                    mx = max(mx, 1024)  # long-form requests keep the full budget
                g.write(json.dumps(dict(id=f"{r['id']}_{j}", messages=msgs, max_new=mx), ensure_ascii=False) + "\n")
    print("IFRL_BUILD", name, len(reqs), "prompts x", k, json.dumps(Counter(len(r["user_turns"]) for r in reqs)))


PLACE = {"en": "Sure.", "zh": "好的。"}


def long_need(checks):
    """Characters an answer needs for the request's length constraints (0 if none): 'at least N words', N paragraphs,
    'at least N sentences'. Round 5 capped samples at 640 tokens and teacher replies at 1,600 chars, which removed exactly
    these prompts' signal (Note answered 30-32 of 34 'at least N words' IFEval prompts too short)."""
    need = 0
    for c in checks:
        k = c["kwargs"] or {}
        if c["id"] == "length_constraints:number_words" and k.get("relation") == "at least":
            need = max(need, 7 * k.get("num_words", 0))
        elif c["id"] == "length_constraints:number_paragraphs":
            need = max(need, 250 * k.get("num_paragraphs", 0))
        elif c["id"] == "length_constraints:number_sentences" and k.get("relation") == "at least":
            need = max(need, 90 * k.get("num_sentences", 0))
    return need


def type_fail_rates(name):
    """Share of samples failing, per constraint type, in round NAME (a sample with several constraints counts for each)."""
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{name}.prompts.jsonl")}
    n, f = Counter(), Counter()
    for l in open(f"{D}/pairs_{name}.gen_out.jsonl"):
        o = json.loads(l); r = P[o["id"].rsplit("_", 1)[0]]
        bad = check(r, o["outputs"][0], o["finish"][0]) is not None
        for c in r["checks"][-1]:
            n[c["id"]] += 1; f[c["id"]] += bad
    return {k: f[k] / n[k] for k in n}


def outputs_by_prompt(name):
    by = {}
    for l in open(f"{D}/pairs_{name}.gen_out.jsonl"):
        o = json.loads(l); by.setdefault(o["id"].rsplit("_", 1)[0], []).append((o["outputs"][0], o["finish"][0]))
    return by


def rescue(name):
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{name}.prompts.jsonl")}
    n = 0
    with open(f"{D}/pairs_{name}.teacher_in.jsonl", "w") as g:
        for pid, outs in outputs_by_prompt(name).items():
            r = P[pid]
            if all(check(r, y, f) is not None for y, f in outs):
                g.write(json.dumps(dict(id=pid, messages=[{"role": "user", "content": r["user_turns"][-1]}], max_new=1536),
                                   ensure_ascii=False) + "\n"); n += 1
    print("IFRL_RESCUE", name, n, "all-fail prompts sent to the teacher")


def check(r, y, fin):
    from tasks import rep_abnormal, score_ifeval_like
    if fin != "stop":
        return "no_stop"
    if not y.strip():
        return "empty"
    if rep_abnormal(y) or soft_rep(y):
        return "repetition"
    g = r["checks"][-1]
    doc = dict(key=0, prompt=r["user_turns"][0], instruction_id_list=[c["id"] for c in g], kwargs=[c["kwargs"] for c in g])
    try:
        return None if score_ifeval_like(doc, y)["prompt_level_strict_acc"] else "constraint"
    except Exception:
        return "error"


def assemble(name, seed=5):
    rng = random.Random(seed)
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{name}.prompts.jsonl")}
    by = {}
    for l in open(f"{D}/pairs_{name}.gen_out.jsonl"):
        o = json.loads(l); pid = o["id"].rsplit("_", 1)[0]
        by.setdefault(pid, []).append((o["outputs"][0], o["finish"][0]))
    st, rows, npass = Counter(), [], []
    for pid, outs in by.items():
        r = P[pid]
        res = [(y, check(r, y, f)) for y, f in outs]
        ok = [y for y, w in res if w is None]
        bad = [(y, w) for y, w in res if w is not None]
        npass.append(len(ok) / len(res))
        for _, w in res:
            st[w or "pass"] += 1
        if not ok or not bad:
            st["prompt_all_" + ("fail" if not ok else "pass")] += 1
            continue
        med = sorted(len(y) for y in ok)[len(ok) // 2]
        ch = min(ok, key=lambda y: abs(len(y) - med))
        if not os.environ.get("IFRL_KEEP_NOSTOP"):  # a sample cut at the length cap is not a real failure to stop:
            bad = [t for t in bad if t[1] != "no_stop"]  # using it as rejected teaches shorter answers (Canto round 1: 14% of pairs)
            if not bad:
                st["prompt_only_truncated"] += 1; continue
        bad.sort(key=lambda t: {"constraint": 0, "repetition": 1, "no_stop": 2}.get(t[1], 3))
        rj, why = bad[0] if bad[0][1] == "constraint" else rng.choice(bad)
        msgs = []
        for t, u in enumerate(r["user_turns"][:-1]):
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": PLACE[r["lang"]]}]
        msgs.append({"role": "user", "content": r["user_turns"][-1]})
        rows.append(dict(id=pid, kind="ifrl:" + why, messages=msgs, chosen=ch, rejected=rj))
    tp = f"{D}/pairs_{name}.teacher_out.jsonl"
    if os.path.exists(tp):  # rescue pairs for all-fail prompts
        tst = Counter()
        for l in open(tp):
            o = json.loads(l); pid = o["id"]; r = P[pid]; t = o["outputs"][0]
            w = check(r, t, o["finish"][0])
            tst[w or "teacher_pass"] += 1
            if w is not None or "<think>" in t:
                continue
            if len(t) > max(1600, 1.6 * long_need(r["checks"][-1])):  # long replies only where the request needs them
                tst["teacher_too_long"] += 1; continue
            fails = [(y, check(r, y, f)) for y, f in by[pid]]
            fails = [x for x in fails if x[1] == "constraint"] or [x for x in fails if x[1] != "no_stop"] or fails
            rj, why = min(fails, key=lambda x: abs(len(x[0]) - len(t)))
            rows.append(dict(id=pid + "_t", kind="ifrl_rescue:" + why, messages=[{"role": "user", "content": r["user_turns"][-1]}],
                             chosen=t, rejected=rj))
        print("IFRL_RESCUE_STATS", name, json.dumps(dict(tst)))
    rng.shuffle(rows)
    with open(f"{D}/pairs_{name}.jsonl", "w") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    print("IFRL_STATS", name, json.dumps(dict(st)), "mean_pass_rate", round(100 * sum(npass) / max(1, len(npass)), 1))
    print("IFRL_PAIRS", name, len(rows), json.dumps(Counter(x["kind"] for x in rows)),
          "chosen_longer", round(sum(len(x["chosen"]) > len(x["rejected"]) for x in rows) / max(1, len(rows)), 2))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == "rescue":
        rescue(sys.argv[2])
    else:
        assemble(sys.argv[2])
