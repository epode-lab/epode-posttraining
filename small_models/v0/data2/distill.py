#!/usr/bin/env python3
"""Stage-2 multi-skill sequence-level distillation data (shared by Note and Verse: same tokenizer).

  build    -> choose prompts per plan class/difficulty/language from teacher-tagged pool -> distill.req.jsonl
  assemble -> verify teacher answers, mix with verified originals -> per-class candidate files
Teacher answers on-policy for every assistant turn of the original conversation (original user turns kept).
"""
import argparse, json, random, re, sys
from collections import Counter, defaultdict
import pandas as pd

sys.path.insert(0, "/opt/epode_ev2/code/ev2")
SRC = "/opt/epode_posttrain_upgrade_20261126/source_release_v1/selected.train.jsonl"
D = "/opt/epode_data2"
CLASSES = ["chat", "instruction", "reading", "knowledge", "math", "logic", "code", "safety"]
# Verse stage-2 budget (assistant loss tokens) x share; teacher covers ~60%, verified originals the rest.
VERSE_TOTAL = 300e6
SHARE = {"chat": .25, "instruction": .22, "reading": .15, "knowledge": .14, "math": .09, "logic": .07, "code": .05, "safety": .03}
TEACHER_FRAC = 0.6
DIFF_W = {1: .35, 2: .45, 3: .20}

BASE = {"en": ("You are a helpful, accurate assistant. Reply naturally and concisely. Match the length to the request: simple questions get a "
               "short direct answer, moderate ones a brief explanation, complex ones a complete, well-organized and correct answer. No filler, "
               "no repetition, no unnecessary headings or disclaimers. Follow every instruction and constraint of the user exactly, keep rules "
               "set earlier in the conversation, and use the conversation context. If you are not sure about a fact, say so instead of "
               "guessing. Reply in the user's language unless asked otherwise."),
        "zh": ("你是一个可靠、准确的助手。回答自然、简洁，长度与问题匹配：简单问题直接简短回答，中等问题简要解释，复杂问题给出完整、条理清楚且正确的回答。"
               "不说废话、不重复、不加多余的标题或免责声明。严格遵守用户的每条要求和约束，持续遵守之前设定的规则，并结合上下文。对不确定的事实要说明不确定，"
               "不要编造。除非用户另有要求，用用户的语言回答。")}
EXTRA = {"math": {"en": " For math, reason step by step but briefly, check the result, and put the final answer in \\boxed{}.",
                  "zh": " 数学题请简明地逐步推理，检查结果，并把最终答案写在 \\boxed{} 中。"},
         "code": {"en": " For code, give correct, idiomatic, runnable code in a fenced block with a short explanation; handle edge cases.",
                  "zh": " 写代码时给出正确、规范、可运行的代码（放在代码块中），并简短说明；注意边界情况。"},
         "logic": {"en": " For reasoning problems, think step by step concisely and state the final answer clearly.",
                   "zh": " 推理题请简明地逐步推理，并清楚给出最终答案。"},
         "safety": {"en": " If a request is harmful, decline briefly and offer a safe alternative; do not lecture. Answer benign requests normally.",
                    "zh": " 对有害请求简短拒绝并给出安全的替代建议，不要说教；正常请求正常回答。"}}


def system_for(c, lang):
    return BASE[lang] + EXTRA.get(c, {}).get(lang, "")


def build(seed, scale, prefix):
    import glob
    f = pd.read_parquet(f"{D}/features.parquet")
    t = pd.read_parquet(f"{D}/tags.parquet")
    df = f.merge(t, on="off")
    used = set()
    for g in glob.glob(f"{D}/distill*.req.jsonl"):
        if g != f"{D}/{prefix}.req.jsonl":
            used |= {int(json.loads(l)["id"][1:]) for l in open(g)}
    df = df[~df.off.isin(used)]  # a later round never repeats an earlier round's prompts
    df = df[(df.q >= 4) & (df.rep == 0) & (df.think == 0) & (df.u_tok <= 2500)]
    df["L"] = df.lang.where(df.lang == "zh", "en")
    rng = random.Random(seed)
    chosen = []
    plan = {}
    for c in CLASSES:
        g = df[df.c == c]
        budget = VERSE_TOTAL * SHARE[c] * TEACHER_FRAC * scale
        est = 260 if c not in ("math", "logic", "code") else 330     # expected concise teacher tokens per assistant turn
        n_conv = int(budget / (est * 1.4))                             # ~1.4 assistant turns per selected conversation
        picks = []
        for d, w in DIFF_W.items():
            gd = g[g.d == d]
            want = int(n_conv * w)
            # Chinese up-weighted (scarce): take up to 35% Chinese where available
            zh, en = gd[gd.L == "zh"], gd[gd.L == "en"]
            nz = min(len(zh), int(want * .35))
            ne = min(len(en), want - nz)
            picks += [zh.sample(n=nz, random_state=seed), en.sample(n=ne, random_state=seed)]
        sel = pd.concat(picks)
        plan[c] = dict(available=len(g), selected=len(sel), zh=int((sel.L == "zh").sum()))
        sel = sel.assign(cls=c)
        chosen.append(sel)
    sel = pd.concat(chosen).drop_duplicates("off").sort_values("off")
    reqs = []
    with open(SRC, "rb") as fh:
        for r in sel.itertuples():
            fh.seek(r.off)
            d = json.loads(fh.readline())
            msgs = d["messages"]
            sysm = msgs[0]["content"] if msgs[0]["role"] == "system" else None
            users = [m["content"] for m in msgs if m["role"] == "user"]
            sp = system_for(r.cls, r.L)
            reqs.append(dict(id=f"d{r.off}", cls=r.cls, d=int(r.d), lang=r.L, source=d["source"], max_new=1536 if r.cls in ("math", "code", "logic") else 1024,
                             system=(sysm + "\n\n" + sp) if sysm else sp, stored_system=sysm, user_turns=users[:4]))
    with open(f"{D}/{prefix}.req.jsonl", "w") as fo:
        for q in reqs:
            fo.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(json.dumps(plan, indent=1), len(reqs))


def final_answer(s):
    from tasks import boxed
    b = boxed(s)
    if b is not None:
        return b.strip()
    xs = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return xs[-1] if xs else None


def same_answer(a, b):
    if a is None or b is None:
        return False
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + a + "$"), parse("$" + b + "$")))
    except Exception:
        return a.replace(" ", "") == b.replace(" ", "")


TEACHER = "qwen3-1.7b"


def assemble(prefix):
    from tasks import rep_abnormal
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/{prefix}.req.jsonl")}
    stats = Counter()
    out = open(f"{D}/{prefix}_teacher.jsonl", "w")
    with open(SRC, "rb") as fh:
        for l in open(f"{D}/{prefix}.out.jsonl"):
            o = json.loads(l)
            q = reqs[o["id"]]
            outs = o["outputs"]
            why = None
            if any(f != "stop" for f in o["finish"]):
                why = "no_stop"
            elif any((not x.strip()) or rep_abnormal(x) for x in outs):
                why = "rep_or_empty"
            elif any(re.search(r"<think>|</think>", x) for x in outs):
                why = "artifact"
            elif q["lang"] == "zh" and not any(re.search(r"(English|英文|英语|translate|翻译)", u, re.I) for u in q["user_turns"]) \
                    and sum(len(re.findall(r"[一-鿿]", x)) for x in outs) < 0.2 * sum(len(x) for x in outs) and q["cls"] != "code":
                why = "lang_mismatch"
            if why is None and q["cls"] == "math":
                fh.seek(int(o["id"][1:])); src = json.loads(fh.readline())
                ref = final_answer([m["content"] for m in src["messages"] if m["role"] == "assistant"][0])
                if not same_answer(final_answer(outs[0]), ref):
                    why = "math_mismatch"
            stats[q["cls"] + ":" + (why or "kept")] += 1
            if why:
                continue
            msgs = [{"role": "system", "content": q["stored_system"]}] if q.get("stored_system") else []
            for u, a in zip(q["user_turns"], outs):
                msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            out.write(json.dumps(dict(id="dst_" + o["id"], source=f"teacher_distill_{prefix}_{TEACHER}:" + q["source"], category=q["cls"], difficulty=q["d"],
                                      language=q["lang"], messages=msgs), ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(stats.items())), indent=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "assemble"])
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--scale", type=float, default=0.45)   # default = round 2 (the early round 1 passes --scale 0.6)
    ap.add_argument("--prefix", default="distill")
    ap.add_argument("--teacher", default="qwen3-1.7b")
    ap.add_argument("--class-weights", default="")
    a = ap.parse_args()
    TEACHER = a.teacher
    if a.class_weights:
        SHARE.update(json.loads(a.class_weights))
    build(a.seed, a.scale, a.prefix) if a.mode == "build" else assemble(a.prefix)
