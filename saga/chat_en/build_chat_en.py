#!/usr/bin/env python3
"""build_chat_en.py OUT_JSON (A40, 2026-12-09): English-only chat SFT set for a LoRA finetune of Saga-7B-Instruct.
Format = the model's own chat template (tokenizer_config.json): <|eot|> then per message <|role|>\\n{content}<|reserved_0|>\\n.
Loss on assistant content + its END (<|reserved_0|>, id 9) only. Conversations longer than MAXTOK tokens are dropped.
Chat (~78%): smoltalk smol-magpie-ultra (quality good/excellent, no coding/math categories, every reply <= 1,800 chars),
  everyday-conversations (all), systemchats-30k, smol-constraints, smol-rewrite, smol-summarize; OpenAssistant oasst2 English threads
  (best-ranked reply at each turn, reviewed, not deleted, not synthetic).
Replay (~22%, keeps the instruct model's skills): GSM8K train (concise, ends 'The answer is \\boxed{N}.'), MBPP train/validation/prompt
  (plain code; test split untouched), allenai tulu-3-sft-personas-instruction-following (English IF).
Reply-length caps follow the project lesson that long teacher replies hurt stopping / repetition."""
import glob, json, random, re, sys
import pyarrow.parquet as pq
from tokenizers import Tokenizer
OUT = sys.argv[1]; MAXTOK = 2048; CAP = 1800
H = "/opt/hf_home/hub"
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, END, ROLE = 0, 9, {"user": 4, "assistant": 5, "system": 6}
NL = enc("\n")
rnd = random.Random(20261209)


def render(msgs):
    ids, mask = [EOT], [0]
    for m in msgs:
        body = [ROLE[m["role"]]] + enc("\n" + m["content"].strip())
        tr = 1 if m["role"] == "assistant" else 0
        ids += body + [END] + NL
        mask += [0] + [tr] * (len(body) - 1) + [tr] + [0] * len(NL)
    return ids, mask


def ok(msgs):
    if not msgs or msgs[-1]["role"] != "assistant": return False
    if any(m["role"] not in ROLE or not m["content"].strip() for m in msgs): return False
    return all(len(m["content"]) <= CAP for m in msgs if m["role"] == "assistant")


def rows(path):
    out = []
    for f in sorted(glob.glob(path)): out += pq.read_table(f).to_pylist()
    return out


S = glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data")[0]
pools = {}
mg = [r for r in rows(f"{S}/smol-magpie-ultra/train-*.parquet")
      if r["quality"] in ("good", "excellent") and r["category"] not in ("coding", "math") and ok(r["messages"])]
rnd.shuffle(mg); pools["magpie"] = [r["messages"] for r in mg[:6000]]
for sub, n in (("everyday-conversations", 10**9), ("systemchats-30k", 3000), ("smol-constraints", 2000), ("smol-rewrite", 1000), ("smol-summarize", 1000)):
    rs = [r["messages"] for r in rows(f"{S}/{sub}/train-*.parquet") if ok(r["messages"])]; rnd.shuffle(rs); pools[sub] = rs[:n]

# oasst2 English threads: start at a prompter root, then follow the best-ranked assistant reply and the first reviewed follow-up
O = rows(glob.glob(f"{H}/datasets--OpenAssistant--oasst2/snapshots/*/data")[0] + "/train-*.parquet")
good = lambda r: r["lang"] == "en" and not r["deleted"] and r["review_result"] and not r["synthetic"]
kids = {}
for r in O:
    if good(r) and r["parent_id"]: kids.setdefault(r["parent_id"], []).append(r)
threads = []
for root in O:
    if root["parent_id"] or not good(root) or root["role"] != "prompter": continue
    msgs, cur = [{"role": "user", "content": root["text"]}], root
    for _ in range(3):
        a = sorted([k for k in kids.get(cur["message_id"], []) if k["role"] == "assistant" and k["rank"] is not None], key=lambda k: k["rank"])
        if not a: break
        msgs.append({"role": "assistant", "content": a[0]["text"]}); cur = a[0]
        p = [k for k in kids.get(cur["message_id"], []) if k["role"] == "prompter"]
        if not p: break
        msgs.append({"role": "user", "content": p[0]["text"]}); cur = p[0]
    while msgs and msgs[-1]["role"] != "assistant": msgs.pop()
    if ok(msgs): threads.append(msgs)
pools["oasst2"] = threads

# replay
g = pq.read_table(glob.glob(f"{H}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]).to_pylist(); rnd.shuffle(g)
rep = []
for r in g[:4000]:
    sol, ans = r["answer"].split("####"); sol = re.sub(r"<<[^>]*>>", "", sol).strip(); ans = ans.strip().replace(",", "")
    rep.append(("gsm8k", [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": sol + f"\nThe answer is \\boxed{{{ans}}}."}]))
for sp in ("train", "validation", "prompt"):
    for r in pq.read_table(glob.glob(f"{H}/datasets--google-research-datasets--mbpp/snapshots/*/full/{sp}-*.parquet")[0]).to_pylist():
        q = r["text"] + "\nYour code should pass these tests:\n" + "\n".join(r["test_list"])
        rep.append(("mbpp", [{"role": "user", "content": q}, {"role": "assistant", "content": r["code"].replace("\r\n", "\n")}]))
tp = rows(f"{H}/datasets--allenai--tulu-3-sft-personas-instruction-following/snapshots/*/data/*.parquet")
tl = [r["messages"] for r in tp if ok(r["messages"])]; rnd.shuffle(tl)
rep += [("tulu_if", m) for m in tl[:5000]]

data, stats = [], {}
for k, v in pools.items():
    for m in v: data.append((k, m))
data += rep
OUTL = []
for k, m in data:
    ids, mask = render(m)
    if len(ids) > MAXTOK or sum(mask) == 0: continue
    stats.setdefault(k, [0, 0]); stats[k][0] += 1; stats[k][1] += len(ids)
    OUTL.append(dict(kind=k, ids=ids, mask=mask))
rnd.shuffle(OUTL)
json.dump(OUTL, open(OUT, "w"))
tot = sum(v[1] for v in stats.values())
for k, (n, t) in sorted(stats.items(), key=lambda x: -x[1][1]): print(f"{k:24s} n={n:6d} tokens={t/1e6:6.2f}M ({100*t/tot:4.1f}%)")
print("TOTAL", len(OUTL), "conversations", round(tot / 1e6, 2), "M tokens")
