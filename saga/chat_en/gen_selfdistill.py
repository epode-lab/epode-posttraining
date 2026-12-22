#!/usr/bin/env python3
"""gen_selfdistill.py OUT_JSONL SHARD NSHARDS (A40, 2026-12-09): self-distillation targets for the v3c chat SFT.
v3a (LoRA on third-party chat answers) lost IFEval 69.1 -> 47.0, GSM8K 69.3 -> 50.5 and loops in 29.5% of open answers; merging only
part of the LoRA trades the new skills away (scale 0.5: IFEval 62, memory 37%). So the general part of the SFT set is rebuilt from
Saga-7B-Instruct's OWN replies - the model keeps its way of talking and following instructions, and the LoRA only has to add tools /
RAG / memory on top.
  general  first user turn (+ its system prompt) of the sft_v3.json kinds in GENERAL, decoded back from the token ids. Greedy reply
           (the decoding that scored IFEval 69 / loop 8%); if it does not stop, loops or has assistant boilerplate, up to 2 sampled
           retries (T 0.7, top-p 0.95); still failing -> dropped.
  gsm8k    GSM8K train questions (plain, no tools), 4 samples (T 0.7); kept: the correct one (last number = gold) of median length.
Each output line: {"kind": "sd_<kind>", "messages": [...], "how": "greedy" | "retry" | "correct_k/4"}."""
import collections, glob, json, os, re, sys, time, torch
import pyarrow.parquet as pq
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
OUT, SH, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
CK = os.environ.get("BASE_CK", "/opt/flag_eval/ckpt/saga_instruct.pt"); BS = int(os.environ.get("BS", "40")); MAXNEW = 768
GENERAL = {"pub_no_robots": 6000, "tulu_if": 5000, "magpie": 4997, "notool": 2000, "systemchats": 2500, "constraints": 2000,
           "oasst2": 1200, "everyday": 1094, "rewrite": 800, "summarize": 793}
N_GSM = 3000
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
NL = enc("\n"); ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}; RID = {v: k for k, v in ROLE.items()}
BOILER = re.compile(r"(?i)\b(as an ai|language model|i hope this helps|great question|i'?d be (happy|glad) to|feel free to|let me know if you|certainly!|absolutely!)")


def decode_msgs(ids):
    """token ids of a rendered conversation -> messages (role token, '\\n' + content, END, '\\n')"""
    msgs, cur, role = [], [], None
    for t in ids[1:]:
        if role is None:
            if t in RID: role, cur = RID[t], []
            continue
        if t == END: msgs.append(dict(role=role, content=tok.decode(cur).strip())); role = None
        else: cur.append(t)
    return msgs


def rep_loop(t):
    w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    units = [u.strip() for u in re.split(r"[\n.!?]", t) if len(u.strip()) >= 12]
    return any(v >= 2 for v in collections.Counter(units).values()) or any(v >= 4 for v in collections.Counter(g).values())


def prompt_ids(msgs):
    ids = [EOT]
    for x in msgs: ids += [ROLE[x["role"]]] + enc("\n" + x["content"].strip()) + [END] + NL
    return ids + [ASSIST] + NL


# ---- prompts (identical on every shard; the shard takes every NS-th)
rnd = __import__("random").Random(11)
D = json.load(open("/opt/tmp/chat_en/sft_v3.json")); by = collections.defaultdict(list)
for x in D:
    if x["kind"] in GENERAL: by[x["kind"]].append(x)
jobs = []
for k, n in GENERAL.items():
    xs = by[k]; rnd.shuffle(xs); seen = set()
    for x in xs:
        ms = decode_msgs(x["ids"]); fu = next((i for i, m in enumerate(ms) if m["role"] == "user"), None)
        if fu is None: continue
        p = [m for m in ms[:fu] if m["role"] == "system"] + [ms[fu]]
        key = p[-1]["content"][:300]
        if key in seen or len(p[-1]["content"]) > 6000: continue
        seen.add(key); jobs.append(dict(kind=k, prompt=p))
        if sum(1 for j in jobs if j["kind"] == k) >= n: break
H = "/opt/hf_home/hub"
G = pq.read_table(glob.glob(f"{H}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]).to_pylist(); rnd.shuffle(G)
for r in G[:N_GSM]:
    jobs.append(dict(kind="gsm8k", prompt=[dict(role="user", content=r["question"])], gold=r["answer"].split("####")[-1].strip().replace(",", "")))
jobs = jobs[SH::NS]
if os.environ.get("LIMIT"): L_ = int(os.environ["LIMIT"]); jobs = [j for j in jobs if j["kind"] != "gsm8k"][:L_] + [j for j in jobs if j["kind"] == "gsm8k"][:L_ // 2]
m = build(CK, "/opt/flag_eval/saga_kf7b65.json"); t0 = time.time()


@torch.no_grad()
def gen(prompts, sample, k=1):
    outs = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    bs = max(1, BS // k)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; P = [prompts[i] for i in idx]; L = max(len(x) for x in P)
        ids = torch.tensor([[0] * (L - len(x)) + x for x in P], device="cuda")
        am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in P], device="cuda")
        kw = dict(do_sample=True, temperature=0.7, top_p=0.95, num_return_sequences=k) if sample else dict(do_sample=False)
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=MAXNEW, eos_token_id=[EOT, END, USER], pad_token_id=0, **kw)
        for j, i in enumerate(idx):
            res = []
            for r in range(k):
                g = o[j * k + r, L:].tolist(); s = next((s for s, t in enumerate(g) if t in (EOT, END, USER)), None)
                res.append((tok.decode(g[:s] if s is not None else g).strip(), s is not None))
            outs[i] = res
    return outs


good = lambda t, st: st and len(t) >= 2 and not rep_loop(t) and not BOILER.search(t) and "<tool_call>" not in t
f = open(OUT, "w"); stats = collections.Counter()
gen_jobs = [j for j in jobs if j["kind"] != "gsm8k"]; gsm_jobs = [j for j in jobs if j["kind"] == "gsm8k"]
for c in range(0, len(gen_jobs), 400):
    chunk = gen_jobs[c:c + 400]; P = [prompt_ids(j["prompt"]) for j in chunk]
    res = [r[0] for r in gen(P, False)]; how = ["greedy"] * len(chunk)
    for attempt in range(2):
        bad = [i for i, (t, st) in enumerate(res) if not good(t, st)]
        if not bad: break
        rr = gen([P[i] for i in bad], True)
        for i, r in zip(bad, rr): res[i] = r[0]; how[i] = "retry"
    for j, (t, st), h in zip(chunk, res, how):
        if good(t, st):
            f.write(json.dumps(dict(kind="sd_" + j["kind"], messages=j["prompt"] + [dict(role="assistant", content=t)], how=h), ensure_ascii=False) + "\n"); stats[j["kind"] + "_" + h] += 1
        else: stats[j["kind"] + "_dropped"] += 1
    f.flush(); print(f"general {c + len(chunk)}/{len(gen_jobs)} {time.time() - t0:.0f}s {dict(stats)}", flush=True)
def num_ok(t, gold):
    x = (re.findall(r"-?\d[\d,]*\.?\d*", t) or [""])[-1].replace(",", "").rstrip(".")
    try: return abs(float(x) - float(gold)) < 1e-6
    except ValueError: return False
for c in range(0, len(gsm_jobs), 200):
    chunk = gsm_jobs[c:c + 200]; res = gen([prompt_ids(j["prompt"]) for j in chunk], True, 4)
    for j, rs in zip(chunk, res):
        ok = [t for t, st in rs if good(t, st) and num_ok(t, j["gold"])]
        if ok:
            ok.sort(key=len); t = ok[len(ok) // 2]
            f.write(json.dumps(dict(kind="sd_gsm8k", messages=j["prompt"] + [dict(role="assistant", content=t)], how=f"correct_{len(ok)}/4"), ensure_ascii=False) + "\n"); stats["gsm8k_kept"] += 1
        else: stats["gsm8k_dropped"] += 1
    f.flush(); print(f"gsm8k {c + len(chunk)}/{len(gsm_jobs)} {time.time() - t0:.0f}s kept {stats['gsm8k_kept']}", flush=True)
print("SD_DONE", json.dumps(dict(stats)), round(time.time() - t0), "s", flush=True)
