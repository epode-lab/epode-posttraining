#!/usr/bin/env python3
"""pref_train.py PAIRS_JSONL OUT_DIR  (torchrun, A40 x N, 2026-12-09): on-policy preference optimisation of the chat model with LoRA.
Policy = BASE_CK (the merged SFT model, e.g. run_v3a/merged.pt) + a fresh LoRA (rank R, alpha 2R; attention wqg/wkv/wo, dense + shared
MLP w13/w2). Reference = the same merged model without the LoRA: its sequence log-probs of every chosen / rejected reply are computed once
before training (LoRA B = 0, so the policy equals the reference), sharded over the ranks and all-gathered - training then runs one model.
Loss per pair (APO-zero, the variant that worked best for Saga's preference rounds) with an NLL anchor on the chosen reply:
    L = (1 - sigmoid(beta * (pi_c - ref_c))) + sigmoid(beta * (pi_r - ref_r)) + ANCHOR * NLL(chosen) / tokens(chosen)
Sequence log-prob = sum over the reply tokens incl. its END token. Speed paths as lora_chat_v3.py (grouped MoE GEMM, head only on reply
tokens, no recompute); length-sorted micro-batches of <= TOK_BUDGET tokens; FlexAttention for micro-batches of >= 2,048 tokens.
Env: BASE_CK, LORA_R (64), LR (3e-5), BETA (0.1), ANCHOR (0.1), PAIRS_PER_STEP (64), EPOCHS (2), TOK_BUDGET (4096)."""
import json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
import torch.nn.utils.parametrize as P
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model"); sys.path.insert(0, "/opt/tmp/chat_en")
from flag_eval_build import build
from modeling_epode import _rope
from tokenizers import Tokenizer
import flex_patch
DATA, OUT = sys.argv[1], sys.argv[2]
dist.init_process_group("nccl"); RK, WS = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
E = lambda k, d: os.environ.get(k, d)
CK = E("BASE_CK", "/opt/tmp/chat_en/run_v3a/merged.pt"); CFG = "/opt/flag_eval/saga_kf7b65.json"
R = int(E("LORA_R", "64")); ALPHA = 2 * R; LR = float(E("LR", "3e-5")); BETA = float(E("BETA", "0.1")); ANCHOR = float(E("ANCHOR", "0.1"))
PPS = int(E("PAIRS_PER_STEP", "64")); EPOCHS = int(E("EPOCHS", "2")); TOK = int(E("TOK_BUDGET", "4096"))
os.makedirs(OUT, exist_ok=True)
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, END, ROLE = 0, 9, {"user": 4, "assistant": 5, "system": 6}; NL = enc("\n")


def render(prompt, reply):
    ids = [EOT]
    for x in prompt: ids += [ROLE[x["role"]]] + enc("\n" + x["content"].strip()) + [END] + NL
    body = [5] + enc("\n" + reply.strip()) + [END]
    return ids + body, [0] * len(ids) + [0] + [1] * (len(body) - 1)


pairs = [json.loads(l) for l in open(DATA)]
seqs = []   # 2i = chosen of pair i, 2i+1 = rejected
for p in pairs:
    for r in (p["chosen"], p["rejected"]):
        ids, mk = render(p["prompt"], r); seqs.append((ids[:4096], mk[:4096]))
L = [len(s[0]) for s in seqs]

m = build(CK, CFG); c = m.config
for p_ in m.parameters(): p_.requires_grad_(False)
torch.manual_seed(0)


class LoRA(nn.Module):
    def __init__(s, w):
        super().__init__(); o, i = w.shape
        s.A = nn.Parameter(torch.randn(R, i, device=w.device) / math.sqrt(i)); s.B = nn.Parameter(torch.zeros(o, R, device=w.device))

    def forward(s, w): return w + ((s.B @ s.A) * (ALPHA / R)).to(w.dtype)


targets = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and n.split(".")[-1] in ("wqg", "wkv", "wo", "w13", "w2")]
for n, mod in targets: P.register_parametrization(mod, "weight", LoRA(mod.weight))
lp = [p_ for p_ in m.parameters() if p_.requires_grad]
for p_ in lp: dist.broadcast(p_.data, 0)
flex_patch.patch(m)
INV = _rope(c, c.rope_theta, "cuda"); INV_G = _rope(c, c.rope_theta_global or c.rope_theta, "cuda")


def seq_logps(ix):
    """sum of log p over the reply tokens for the sequences ix (one micro-batch); returns (logps [n], tokens [n])"""
    T = max(L[i] for i in ix)
    if T >= flex_patch.MIN_T: T = flex_patch.pad_len(T)
    ids = torch.tensor([seqs[i][0] + [0] * (T - L[i]) for i in ix], device="cuda")
    msk = torch.tensor([seqs[i][1] + [0] * (T - L[i]) for i in ix], device="cuda")[:, 1:].bool()
    B = ids.size(0); pos = torch.arange(T, device="cuda")[None].expand(B, T); mg, ml = m._masks(None, B, T, 0, ids.device)
    x = m.emb(ids).float() * (c.d ** .5); v1 = None
    for b in m.blocks: x, v1 = b(x, pos, INV_G if b.is_global else INV, mg if b.is_global else ml, v1, None)
    h = m.norm(x)[:, :-1][msk]
    z = F.linear(h.to(m.head.weight.dtype), m.head.weight)
    lp_tok = torch.log_softmax(c.softcap * torch.tanh(z.float() / c.softcap), -1).gather(1, ids[:, 1:][msk][:, None])[:, 0]
    row = torch.arange(B, device="cuda")[:, None].expand_as(msk)[msk]
    return torch.zeros(B, device="cuda").index_add(0, row, lp_tok), msk.sum(1)


def micro(ix):
    ix = sorted(ix, key=lambda i: -L[i]); out, cur = [], []
    for i in ix:
        if cur and L[cur[0]] * (len(cur) + 1) > TOK: out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    return out


# ---- reference log-probs (policy == reference while LoRA B = 0)
t0 = time.time(); ref = torch.zeros(len(seqs), device="cuda")
mine = list(range(RK, len(seqs), WS))
with torch.no_grad():
    for mb in micro(mine):
        lps, _ = seq_logps(mb); ref[torch.tensor(mb, device="cuda")] = lps
dist.all_reduce(ref)
if RK == 0: print(f"REF done {len(seqs)} sequences in {time.time() - t0:.0f}s", flush=True)

order = []
for ep in range(EPOCHS):
    d = list(range(len(pairs))); random.Random(200 + ep).shuffle(d); order += d
steps = len(order) // PPS
opt = torch.optim.AdamW(lp, lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
sched = lambda s: LR * min(1, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * s / steps))
flat = torch.zeros(sum(p_.numel() for p_ in lp), device="cuda")
log = open(f"{OUT}/train_log.jsonl", "a") if RK == 0 else None; t0 = time.time()
for s in range(steps):
    for g in opt.param_groups: g["lr"] = sched(s)
    pi = order[s * PPS:(s + 1) * PPS]; my_pairs = pi[RK::WS]
    # APO-zero is separable: the chosen term depends only on the chosen sequence and the rejected term only on the rejected one, so
    # every sequence of the step is micro-batched on its own (<= TOK_BUDGET tokens) and the margins are assembled afterwards
    ix_all = [2 * q for q in my_pairs] + [2 * q + 1 for q in my_pairs]; got = {}
    for mb in micro(ix_all):
        lps, ntok = seq_logps(mb); r_ = ref[torch.tensor(mb, device="cuda")]
        ch = torch.tensor([i % 2 == 0 for i in mb], device="cuda")
        term = torch.where(ch, 1 - torch.sigmoid(BETA * (lps - r_)) + ANCHOR * (-(lps / ntok.clamp(min=1))), torch.sigmoid(BETA * (lps - r_)))
        (term.sum() / PPS).backward()
        for i, v in zip(mb, (lps - r_).detach().tolist()): got[i] = v
    stat = torch.zeros(4, device="cuda")   # apo, margin, acc, n
    for q in my_pairs:
        dc, dr = got[2 * q], got[2 * q + 1]; marg = BETA * (dc - dr)
        apo = (1 - 1 / (1 + math.exp(-BETA * dc))) + 1 / (1 + math.exp(-BETA * dr))
        stat += torch.tensor([apo, marg, float(marg > 0), 1.0], device="cuda")
    o = 0
    for p_ in lp:
        k = p_.numel(); flat[o:o + k].copy_(p_.grad.reshape(-1) if p_.grad is not None else torch.zeros(k, device="cuda")); o += k
    dist.all_reduce(flat); dist.all_reduce(stat); o = 0
    for p_ in lp:
        k = p_.numel(); p_.grad = flat[o:o + k].view_as(p_).clone(); o += k
    gn = torch.nn.utils.clip_grad_norm_(lp, 1.0).item(); opt.step(); opt.zero_grad(set_to_none=True)
    if RK == 0:
        nn_ = max(stat[3].item(), 1)
        rec = dict(step=s, steps=steps, apo=round(stat[0].item() / nn_, 4), margin=round(stat[1].item() / nn_, 3), acc=round(stat[2].item() / nn_, 3),
                   gnorm=round(gn, 3), lr=sched(s), sec=round(time.time() - t0))
        log.write(json.dumps(rec) + "\n"); log.flush()
        if s % 5 == 0 or s == steps - 1: print("STEP", json.dumps(rec), flush=True)
dist.barrier()
if RK == 0:
    torch.save({n: p_.detach().cpu() for n, p_ in m.named_parameters() if p_.requires_grad}, f"{OUT}/lora.pt")
    sd = dict(torch.load(CK, map_location="cpu", mmap=True, weights_only=False)["model"])
    for n, mod in targets:
        lo = mod.parametrizations.weight[0]; key = n + ".weight"
        sd[key] = (sd[key].float() + (lo.B @ lo.A).float().cpu() * (ALPHA / R)).to(sd[key].dtype)
    torch.save({"model": sd}, f"{OUT}/merged.pt"); print("MERGED ->", f"{OUT}/merged.pt", round(time.time() - t0), "s", flush=True)
dist.barrier(); dist.destroy_process_group()
