#!/usr/bin/env python3
"""resample_base.py IN_JSONL OUT_JSONL SHARD NSHARDS (A40, 2026-12-09): K sampled replies of Saga-7B-Instruct per prompt, for the
instruction-following prompts whose greedy self-distilled reply failed the constraint check. IN: {"id", "messages"} (messages up to
the user turn); OUT: {"id", "cands": [...]} with only replies that stop, do not loop and carry no boilerplate.
Env: K (4), TEMP (0.8), BASE_CK."""
import collections, json, os, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
INP, OUT, SH, NS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
K = int(os.environ.get("K", "4")); TEMP = float(os.environ.get("TEMP", "0.8")); BS = int(os.environ.get("BS", "40"))
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
NL = enc("\n"); ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}
BOILER = re.compile(r"(?i)\b(as an ai|language model|i hope this helps|great question|i'?d be (happy|glad) to|feel free to|let me know if you|certainly!|absolutely!)")


def loops(t):
    w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    units = [u.strip() for u in re.split(r"[\n.!?]", t) if len(u.strip()) >= 12]
    return any(v >= 2 for v in collections.Counter(units).values()) or any(v >= 4 for v in collections.Counter(g).values())


def prompt_ids(msgs):
    ids = [EOT]
    for x in msgs: ids += [ROLE[x["role"]]] + enc("\n" + x["content"].strip()) + [END] + NL
    return ids + [ASSIST] + NL


rows = [json.loads(l) for l in open(INP)][SH::NS]
m = build(os.environ.get("BASE_CK", "/opt/flag_eval/ckpt/saga_instruct.pt"), "/opt/flag_eval/saga_kf7b65.json"); t0 = time.time()
P = [prompt_ids(r["messages"]) for r in rows]; order = sorted(range(len(P)), key=lambda i: -len(P[i])); bs = max(1, BS // K)
with open(OUT, "w") as f, torch.no_grad():
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; X = [P[i] for i in idx]; L = max(len(x) for x in X)
        ids = torch.tensor([[0] * (L - len(x)) + x for x in X], device="cuda")
        am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in X], device="cuda")
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=1024, do_sample=True, temperature=TEMP, top_p=0.95,
                       num_return_sequences=K, eos_token_id=[EOT, END, USER], pad_token_id=0)
        for j, i in enumerate(idx):
            cands = []
            for r in range(K):
                g = o[j * K + r, L:].tolist(); s = next((s for s, t in enumerate(g) if t in (EOT, END, USER)), None)
                t = tok.decode(g[:s] if s is not None else g).strip()
                if s is not None and t and not loops(t) and not BOILER.search(t.replace("’", "'")): cands.append(t)
            f.write(json.dumps(dict(id=rows[i]["id"], cands=cands), ensure_ascii=False) + "\n")
        if (b // bs) % 25 == 0: print(f"{b + len(idx)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
print("RESAMPLE_DONE", len(rows), round(time.time() - t0), "s", flush=True)
