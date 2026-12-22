#!/usr/bin/env python3
"""pref_sample_score.py CKPT PROMPTS_JSONL OUT_PAIRS_JSONL [SHARD NSHARDS] (A40, 2026-12-09): on-policy sampling + rule scoring + pairing.
For every prompt the policy samples K replies (temperature 0.8, top-p 0.95, up to 384 new tokens, stop on END / EOT / <|user|>); each reply
gets a score in [0, 1] from verifiable rules, and the prompt yields one (chosen, rejected) pair when its best and worst replies differ by
>= 0.5 (chosen = the shortest reply among the best). Scores per kind:
  calc       1 if the reply is only calculator call lines and one expression evaluates to an annotated step value or the final answer
  apigen / weather / units / time   1 if the call names equal the expected names and every expected argument matches (0.5 names only)
  notool     1 if no call and the reply is direct (<= 1,500 chars, no boilerplate)
  rag_*      answerable: 1 if the gold answer is in the reply and the gold document is cited; unanswerable: 1 if it says the documents
             do not contain it (and cites nothing)
  mem        1 if every remembered value is used
  every kind: 0 when the reply does not stop, loops, or is malformed; -0.3 for assistant boilerplate (floored at 0)
Also writes OUT_PAIRS_JSONL.stats.json: per-kind mean score of the samples (a proxy of the policy's pass rate) and pair counts."""
import json, os, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model"); sys.path.insert(0, "/opt/tmp/chat_en")
from flag_eval_build import build
from tokenizers import Tokenizer
from tools_common import parse_call, safe_eval
ck, PROMPTS, OUT = sys.argv[1:4]
SH, NS = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
K = int(os.environ.get("K", "8")); MAXNEW = int(os.environ.get("MAXNEW", "384"))   # 12-10: IF prompts need longer replies (MAXNEW=768)
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
NL = enc("\n"); ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}
BOILER = re.compile(r"(?i)\b(as an ai|language model|i hope this helps|great question|i'?d be (happy|glad) to|feel free to|let me know if you|certainly!|absolutely!)")
NOT = re.compile(r"(?i)((doesn'?t|does not|don'?t|do not|isn'?t|is not|aren'?t|can'?t|cannot|couldn'?t|no|none of (the|these))\b.{0,40}\b(say|mention|cover|contain|answer|find|found|include|information|state|give)|not (in|mentioned|stated|covered|given|provided) (in )?(the |these )?(documents?|sources?|passages?|texts?))")
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
m = build(ck, "/opt/flag_eval/saga_kf7b65.json"); t0 = time.time()
P = [json.loads(l) for l in open(PROMPTS)][SH::NS]


def prompt_ids(msgs):
    ids = [EOT]
    for x in msgs: ids += [ROLE[x["role"]]] + enc("\n" + x["content"].strip()) + [END] + NL
    return ids + [ASSIST] + NL


@torch.no_grad()
def sample(batch_ids):
    L = max(len(x) for x in batch_ids)
    ids = torch.tensor([[0] * (L - len(x)) + x for x in batch_ids], device="cuda")
    am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in batch_ids], device="cuda")
    o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=MAXNEW, do_sample=True, temperature=0.8, top_p=0.95,
                   num_return_sequences=K, eos_token_id=[EOT, END, USER], pad_token_id=0)
    res = []
    for row in o:
        g = row[L:].tolist(); k = next((k for k, t in enumerate(g) if t in (EOT, END, USER)), None)
        res.append((tok.decode(g[:k] if k is not None else g).strip(), k is not None))
    return [res[i * K:(i + 1) * K] for i in range(len(batch_ids))]


def calls_of(r):
    lines = [l for l in r.strip().split("\n") if l.strip()]
    if not lines or not all("<tool_call>" in l for l in lines): return None
    cs = [parse_call(l) for l in lines]
    return cs if all(cs) else "bad"


def loops(t):
    w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    units = [u.strip() for u in re.split(r"[\n.!?]", t) if len(u.strip()) >= 12]
    from collections import Counter
    return any(v >= 2 for v in Counter(units).values()) or any(v >= 4 for v in Counter(g).values())


def num_eq(a, b):
    try: return abs(float(str(a).replace(",", "")) - float(str(b).replace(",", ""))) < 1e-6
    except Exception: return False


def arg_eq(a, b):
    return num_eq(a, b) or norm(a) == norm(b)


IFD = {}


def if_score(p, r):
    # 12-10: instruction-following prompts (tulu IF with the Qwen-extracted IFEval spec): share of the instructions lm-eval's IFEval
    # checker finds followed (strict); 1.0 only when all are
    from lm_eval.tasks.ifeval import utils as U
    d = dict(key=0, prompt=p["prompt"][-1]["content"], instruction_id_list=p["expect"]["ids"], kwargs=p["expect"]["kwargs"])
    try: s = U.process_results(d, [r])
    except Exception: return 0.0
    v = s["inst_level_strict_acc"]; return sum(v) / max(1, len(v))


def score(p, r, stopped):
    if not stopped or loops(r): return 0.0
    k, e = p["kind"], p["expect"]
    if k == "ifc":
        s = if_score(p, r)
        return max(0.0, s - 0.3) if BOILER.search(r) else s
    cs = calls_of(r)
    if "<tool_call>" in r and cs in (None, "bad"): return 0.0
    if k == "calc":
        if not cs: return 0.0
        for n, a in cs:
            if n != "calculator": return 0.0
            try: v = safe_eval(str(a.get("expression", "")))
            except Exception: return 0.0
            if any(num_eq(v, x) for x in e["step_values"] + [e["final"]]): return 1.0
        return 0.0
    if k in ("apigen", "weather", "units", "time", "search"):   # 12-10: "search" = questions that need the search tool (p1c stopped searching)
        if not cs: return 0.0
        want = sorted(c["name"] for c in e["calls"]); got = sorted(n for n, _ in cs)
        if want != got: return 0.0
        for c in e["calls"]:
            if not any(n == c["name"] and all(kk in a and arg_eq(a[kk], vv) for kk, vv in c["arguments"].items()) for n, a in cs): return 0.5
        return 1.0
    s = 1.0
    if cs: return 0.0
    if k == "notool":
        if len(r) > 1500: s = 0.5
    elif k.startswith("rag_"):
        if e["answerable"]: s = 1.0 if norm(e["answer"]) in norm(r) and all(f"[{c}]" in r for c in e["cite"]) else (0.5 if norm(e["answer"]) in norm(r) else 0.0)
        else: s = 1.0 if NOT.search(r) and not re.search(r"\[\d+\]", r) else 0.0
    elif k == "mem":
        s = 1.0 if all(norm(v) in norm(r) for v in e["values"]) else 0.0
    if BOILER.search(r): s = max(0.0, s - 0.3)
    return s


# 12-10: pairs are appended to OUT as each batch finishes and a restart skips the prompts already in OUT.done, so a run can be stopped
# (e.g. to give the GPUs to an Odyssey eval) and resumed without losing work
pairs, stats = [], {}
DONE = OUT + ".done"; seen = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
P = [p for p in P if p["id"] not in seen]
fo, fd = open(OUT, "a"), open(DONE, "a")
B = 6
for i in range(0, len(P), B):
    chunk = P[i:i + B]
    outs = sample([prompt_ids(p["prompt"]) for p in chunk])
    for p, samples in zip(chunk, outs):
        sc = [(score(p, r, st), r) for r, st in samples]
        d = stats.setdefault(p["kind"], dict(prompts=0, mean=0.0, pairs=0)); d["prompts"] += 1; d["mean"] += sum(s for s, _ in sc) / K
        best = max(s for s, _ in sc); worst = min(s for s, _ in sc)
        if best - worst >= 0.5:
            ch = min((x for x in sc if x[0] == best), key=lambda x: len(x[1]))[1]
            rj = max((x for x in sc if x[0] == worst), key=lambda x: len(x[1]))[1]
            new = [dict(id=p["id"], kind=p["kind"], prompt=p["prompt"], chosen=ch, rejected=rj, s_chosen=best, s_rejected=worst)]; d["pairs"] += 1
            if p["kind"].startswith("rag_") and not p["expect"]["answerable"]:
                new.append(dict(new[0], id=p["id"] + "-x2"))   # v3a eval: half of the unanswerable questions got a cited made-up answer -> double weight
            for x in new: fo.write(json.dumps(x, ensure_ascii=False) + "\n")
            pairs += new
        fd.write(p["id"] + "\n")
    fo.flush(); fd.flush()
    if (i // B) % 20 == 0: print(f"{i + len(chunk)}/{len(P)} prompts, {len(pairs)} pairs, {time.time() - t0:.0f}s", flush=True)
for d in stats.values(): d["mean"] = round(d["mean"] / max(1, d["prompts"]), 3)
json.dump(stats, open(OUT + ".stats.json", "w"), indent=1)
print("PREF_DONE", len(pairs), json.dumps(stats), flush=True)
