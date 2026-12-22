#!/usr/bin/env python3
"""rag_mem_eval.py CKPT HELDOUT_JSON OUT_JSON (A40, 2026-12-09): held-out RAG and memory evaluation (heldout_rag_mem.json from
gen_rag_mem_pro.py: SQuAD v2 / HotpotQA / SciQ validation documents, memory conversations from another seed).
  rag_*    prompt = system + the first user turn (documents in the system or user message); scored on the first answer:
           answerable  -> the gold answer appears in the reply (normalised) and the gold document is cited as [k]
           unanswerable -> the reply says the documents do not contain it (and does not invent an answer)
  mem_conv prompt = the whole conversation up to the last user turn (earlier replies are the reference ones); success = the reply uses
           the remembered fact (its value, or 'vegetarian' / the name)
Greedy, stop on END / EOT / <|user|>, 256 new tokens. Also reports reply length and the share of replies with any [k] citation."""
import json, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, held, out = sys.argv[1:4]
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
NL = enc("\n"); ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}
m = build(ck, "/opt/flag_eval/saga_kf7b65.json"); t0 = time.time()
NOT = re.compile(r"(?i)(doesn'?t|does not|don'?t|do not|isn'?t|is not|can'?t|cannot|couldn'?t|no)\b.{0,40}\b(say|mention|cover|contain|answer|find|found|include|information)")
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def prompt_ids(msgs):
    ids = [EOT]
    for x in msgs: ids += [ROLE[x["role"]]] + enc("\n" + x["content"].strip()) + [END] + NL
    return ids + [ASSIST] + NL


@torch.no_grad()
def gen(prompts, n_new=256, bs=12):
    outs = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; P = [prompts[i] for i in idx]; L = max(len(x) for x in P)
        ids = torch.tensor([[0] * (L - len(x)) + x for x in P], device="cuda")
        am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in P], device="cuda")
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=n_new, do_sample=False, eos_token_id=[EOT, END, USER], pad_token_id=0)
        for j, i in enumerate(idx):
            g = o[j, L:].tolist(); k = next((k for k, t in enumerate(g) if t in (EOT, END, USER)), None)
            outs[i] = tok.decode(g[:k] if k is not None else g).strip()
    return outs


T = json.load(open(held)); items = []
for t in T:
    ms = t["messages"]
    if t["kind"].startswith("rag_"):
        fu = next(i for i, x in enumerate(ms) if x["role"] == "user"); ref = ms[fu + 1]["content"]
        cite = re.findall(r"\[(\d+)\]", ref); ans = re.sub(r"\s*(\[\d+\])+\s*$", "", ref).rstrip(".")
        items.append(dict(kind=t["kind"], prompt=ms[:fu + 1], answerable=bool(cite), gold=ans, cite=cite))
    else:
        lu = max(i for i, x in enumerate(ms) if x["role"] == "user"); ref = ms[lu + 1]["content"]
        vals = [v for _, v in t["facts"] if v and v in ref] or (["vegetarian"] if "vegetarian" in ref.lower() else [])
        items.append(dict(kind="mem_conv", prompt=ms[:lu + 1], vals=vals, ref=ref))
res = gen([prompt_ids(x["prompt"]) for x in items])
agg = {}
for x, r in zip(items, res):
    x["reply"] = r
    if x["kind"] == "mem_conv":
        ok = bool(x["vals"]) and all(norm(v) in norm(r) for v in x["vals"])
        sub = "mem_conv"
    elif x["answerable"]:
        ok = norm(x["gold"]) in norm(r); x["cited_right"] = all(f"[{c}]" in r for c in x["cite"]); sub = x["kind"] + "_answerable"
    else:
        ok = bool(NOT.search(r)) and not re.search(r"\[\d+\]", r); sub = x["kind"] + "_unanswerable"
    x["ok"] = ok
    a = agg.setdefault(sub, dict(n=0, ok=0, cited=0, cited_right=0, chars=0))
    a["n"] += 1; a["ok"] += ok; a["cited"] += bool(re.search(r"\[\d+\]", r)); a["cited_right"] += x.get("cited_right", False); a["chars"] += len(r)
SC = {k: dict(n=a["n"], success=round(100 * a["ok"] / a["n"], 1), any_citation=round(100 * a["cited"] / a["n"], 1),
              right_citation=round(100 * a["cited_right"] / a["n"], 1), chars=round(a["chars"] / a["n"])) for k, a in sorted(agg.items())}
json.dump(dict(ckpt=ck, scores=SC, items=[{k: v for k, v in x.items() if k != "prompt"} | {"question": x["prompt"][-1]["content"][-400:]} for x in items],
               seconds=round(time.time() - t0)), open(out, "w"), ensure_ascii=False, indent=1)
for k, v in SC.items(): print("RAGMEM", k, json.dumps(v), flush=True)
