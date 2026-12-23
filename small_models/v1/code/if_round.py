"""if_round.py — instruction-following round with a verifiable reward (the official IFEval constraint checkers).

  build  ROWS.jsonl OUT_PROMPTS.jsonl N          new prompts: a base request from the training pool (single-turn, English) plus
                                                 1-2 constraints sampled from the IFEval instruction registry with random
                                                 parameters. None of the 541 IFEval prompts is used; only the checker classes.
  sample MODEL_DIR PROMPTS.jsonl OUT.jsonl K     the model answers each prompt K times (temperature 0.8); every answer is
                                                 checked: all constraints followed, stopped by itself, no loop.
  pairs  SAMPLES.jsonl OUT_PAIRS.jsonl           one preference pair per prompt that has both a passing and a failing answer:
                                                 chosen = the passing answer of median length, rejected = a failing one.
Disclosure: the constraint wordings are those of the IFEval registry (the released Instruct models were trained the same way).
"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SKIP = {"language:response_language"}


def registry():
    from lm_eval.tasks.ifeval import instructions_registry as R
    return R.INSTRUCTION_DICT, R.INSTRUCTION_CONFLICTS


def build(rows_path, out, n, seed=1220, prefix="if"):
    D, C = registry(); rnd = random.Random(seed); random.seed(seed)
    ids = [i for i in D if i not in SKIP]
    bases = []
    for l in open(rows_path):
        r = json.loads(l)
        us = [m["content"] for m in r["messages"] if m["role"] == "user"]
        if r.get("language", "en") == "en" and r.get("domain") in ("general", "rewrite", "summarize") and len(us) == 1 and 20 <= len(us[0]) <= 600:
            bases.append(us[0])
    rnd.shuffle(bases); k = 0; j = 0
    with open(out, "w") as f:
        while k < n and j < 4 * n:                      # a base request may be reused with different constraints
            b = bases[j % len(bases)]; j += 1
            first = rnd.choice(ids); chosen = [first]
            if rnd.random() < 0.45:
                ok = [i for i in ids if i != first and i not in C.get(first, set()) and first not in C.get(i, set())]
                if ok:
                    chosen.append(rnd.choice(ok))
            descs, kwargs = [], []
            try:
                for i in chosen:
                    inst = D[i](i)
                    d = inst.build_description(prompt_to_repeat=b) if i == "combination:repeat_prompt" else inst.build_description()
                    descs.append(d); kwargs.append(inst.get_instruction_args() or {})
            except Exception:
                continue
            f.write(json.dumps(dict(id=f"{prefix}_{k:06d}", prompt=b.strip() + " " + " ".join(descs), instruction_id_list=chosen, kwargs=kwargs)) + "\n"); k += 1
    print(json.dumps(dict(prompts=k, bases=len(bases))))


def verified(prompts_path, teacher_out, out):
    """Supervised rows: teacher answers that finished by themselves and pass every constraint checker."""
    P = {json.loads(l)["id"]: json.loads(l) for l in open(prompts_path)}; n = bad = 0
    from collections import Counter
    fail = Counter()
    with open(out, "w") as f:
        for l in open(teacher_out):
            r = json.loads(l); t = r.get("teacher"); p = P.get(r["id"])
            if not t or not p or any(x != "stop" for x in t["finish"]):
                bad += 1; continue
            a = t["messages"][-1]["content"]
            if not follows(p, a):
                bad += 1; fail.update(p["instruction_id_list"]); continue
            f.write(json.dumps(dict(id=r["id"], src="ifeval_style_sft", domain="constraints", language="en",
                                    messages=[{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": a}]), ensure_ascii=False) + "\n"); n += 1
    print(json.dumps(dict(verified=n, rejected=bad, most_failed=dict(fail.most_common(6)))))


def follows(row, text):
    D, _ = registry()
    for i, kw in zip(row["instruction_id_list"], row["kwargs"]):
        inst = D[i](i)
        inst.build_description(**{k: v for k, v in kw.items() if v is not None})
        if not (text.strip() and inst.check_following(text)):
            return False
    return True


def sample(model_dir, prompts_path, out, k):
    import torch
    from transformers import AutoModelForCausalLM
    from chat_render import Renderer
    from chat_eval import loops
    from onpolicy_gen import gen
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    R = Renderer(os.path.join(model_dir, "tokenizer.json"))
    rows = [json.loads(l) for l in open(prompts_path)]
    pr = [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in rows]
    ans = [[] for _ in rows]
    for _ in range(k):
        o = gen(model, R, pr, 448, 256, dev, 0.8)
        for i, (text, stop, n) in enumerate(o):
            ok = stop and not loops(text) and follows(rows[i], text)
            ans[i].append(dict(text=text, tokens=n, stop=stop, ok=bool(ok)))
    npass = sum(a["ok"] for x in ans for a in x); mixed = sum(1 for x in ans if any(a["ok"] for a in x) and not all(a["ok"] for a in x))
    with open(out, "w") as f:
        for r, a in zip(rows, ans):
            f.write(json.dumps(dict(r, answers=a), ensure_ascii=False) + "\n")
    print(json.dumps(dict(prompts=len(rows), samples=len(rows) * k, pass_rate=round(100 * npass / (len(rows) * k), 2), mixed_prompts=mixed)))


def pairs(inp, out, teacher_out=None):
    """teacher_out (optional): teacher_gen output for the same prompts; a teacher answer that passes the checker is the chosen
    answer for prompts where none of the model's own samples passed."""
    rnd = random.Random(1220); n = own = 0; teach = {}
    if teacher_out and os.path.exists(teacher_out):
        for l in open(teacher_out):
            r = json.loads(l); t = r.get("teacher")
            if t and all(f == "stop" for f in t["finish"]):
                teach[r["id"]] = t["messages"][-1]["content"]
    with open(out, "w") as f:
        for l in open(inp):
            r = json.loads(l); ok = sorted([a for a in r["answers"] if a["ok"]], key=lambda a: a["tokens"]); bad = [a for a in r["answers"] if not a["ok"] and a["text"].strip()]
            if not bad:
                continue
            if ok:
                c = ok[len(ok) // 2]["text"]; own += 1
            elif r["id"] in teach and follows(r, teach[r["id"]]):
                c = teach[r["id"]]
            else:
                continue
            b = rnd.choice(bad)
            f.write(json.dumps(dict(id=r["id"], src="ifeval_style", flags=["constraint"], messages=[{"role": "user", "content": r["prompt"]}],
                                    chosen=c, rejected=b["text"], rejected_stop=b["stop"]), ensure_ascii=False) + "\n"); n += 1
    print(json.dumps(dict(pairs=n, chosen_from_own_samples=own, chosen_from_teacher=n - own)))


def tasks(prompts_path, out):
    """teacher_gen input for the prompts (normalized rows, domain 'constraints')."""
    with open(out, "w") as f:
        for l in open(prompts_path):
            r = json.loads(l)
            f.write(json.dumps(dict(id=r["id"], domain="constraints", language="en", messages=[{"role": "user", "content": r["prompt"]}])) + "\n")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "build":
        build(a[2], a[3], int(a[4]), int(a[5]) if len(a) > 5 else 1220, a[6] if len(a) > 6 else "if")
    elif a[1] == "verified":
        verified(a[2], a[3], a[4])
    elif a[1] == "sample":
        sample(a[2], a[3], a[4], int(a[5]))
    elif a[1] == "pairs":
        pairs(a[2], a[3], a[4] if len(a) > 4 else None)
    elif a[1] == "tasks":
        tasks(a[2], a[3])
