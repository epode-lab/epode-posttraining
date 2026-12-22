#!/usr/bin/env python3
"""lora_chat_v3b.py DATA_JSON OUT_DIR  (torchrun, A40 x N, 2026-12-09): lora_chat_v3.py + FlexAttention for micro-batches of >= 2,048 tokens
(flex_patch.py, 2.1x on T 4096) + continuation: INIT_LORA (a saved lora_stepN.pt) and START_STEP (skip the first N steps of the same
plan; the LR schedule continues from there with a short re-warmup for the fresh AdamW state).
Based on lora_chat_v3.py:
Speed-ups over lora_chat_en_ddp.py, each measured on one A40 with identical first-step loss (bench_train.py):
  * MoE experts as torch._grouped_mm with autograd (launcher sets EPODE_MOE_GROUPED=1)                   1.35k -> 2.42k tok/s
  * blocks called directly; final norm + tied LM head + softcap + CE only on supervised positions          -> 2.55k tok/s, 26 GB
  * length-bucketed steps over the whole data (padding 27% -> ~1%), steps of ~TOKENS_PER_STEP real tokens
  * per-block activation checkpointing switchable (CKPT=0 when the micro-batch budget fits)
  * ranks get sequences of a step balanced by tokens (longest-first greedy); LoRA grads all-reduced as one flat buffer
Loss = sum of supervised-token CE / the step's global supervised-token count, so the all-reduced gradient is the exact full-step gradient.
LoRA rank R (alpha 2R) on attention wqg/wkv/wo and dense + shared-expert MLP w13/w2; routers, routed experts and biases frozen.
Rank 0 writes train_log.jsonl, lora_stepN.pt every SAVE_EVERY steps, lora.pt and OUT_DIR/merged.pt ({"model": sd}) at the end."""
import json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
import torch.nn.utils.parametrize as P
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from modeling_epode import _rope
sys.path.insert(0, "/opt/tmp/chat_en"); import flex_patch
DATA, OUT = sys.argv[1], sys.argv[2]
dist.init_process_group("nccl"); RK, WS = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
E = lambda k, d: os.environ.get(k, d)
CK, CFG = E("BASE_CK", "/opt/flag_eval/ckpt/saga_instruct.pt"), "/opt/flag_eval/saga_kf7b65.json"
R = int(E("LORA_R", "128")); ALPHA = 2 * R; LR = float(E("LR", "1e-4")); MIN_LR = float(E("MIN_LR_FRAC", "0.1"))
TPS = int(E("TOKENS_PER_STEP", "32768")); TOK = int(E("TOK_BUDGET", "12288")); USE_CK = E("CKPT", "1") == "1"
EPOCHS = int(E("EPOCHS", "2")); SAVE_EVERY = int(E("SAVE_EVERY", "150")); WARM = int(E("WARMUP", "30")); MAXS = int(E("MAX_STEPS", "1000000000"))
os.makedirs(OUT, exist_ok=True)
m = build(CK, CFG); c = m.config
for p in m.parameters(): p.requires_grad_(False)
torch.manual_seed(0)


class LoRA(nn.Module):
    def __init__(s, w):
        super().__init__(); o, i = w.shape
        s.A = nn.Parameter(torch.randn(R, i, device=w.device) / math.sqrt(i)); s.B = nn.Parameter(torch.zeros(o, R, device=w.device))

    def forward(s, w): return w + ((s.B @ s.A) * (ALPHA / R)).to(w.dtype)


targets = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and n.split(".")[-1] in ("wqg", "wkv", "wo", "w13", "w2")]
for n, mod in targets: P.register_parametrization(mod, "weight", LoRA(mod.weight))
lp = [p for p in m.parameters() if p.requires_grad]
INIT = E("INIT_LORA", ""); START = int(E("START_STEP", "0"))
if INIT:
    sd0 = torch.load(INIT, map_location="cpu"); named = dict(m.named_parameters())
    for k, v in sd0.items(): named[k].data.copy_(v.to(named[k].device))
for p in lp: dist.broadcast(p.data, 0)
flex_patch.patch(m)
flat = torch.zeros(sum(p.numel() for p in lp), device="cuda", dtype=torch.float32)
if RK == 0: print("LORA modules", len(targets), "rank", R, "params", flat.numel(), "LR", LR, "world", WS, "ckpt", USE_CK, "tok/step", TPS, flush=True)
m.train()
INV = _rope(c, c.rope_theta, "cuda"); INV_G = _rope(c, c.rope_theta_global or c.rope_theta, "cuda")


def loss_sum(ids, msk):
    B, T = ids.shape
    pos = torch.arange(T, device=ids.device)[None].expand(B, T)
    mg, ml = m._masks(None, B, T, 0, ids.device)
    x = m.emb(ids).float() * (c.d ** .5); v1 = None
    for b in m.blocks:
        args = (x, pos, INV_G if b.is_global else INV, mg if b.is_global else ml, v1, None)
        x, v1 = checkpoint(b.forward, *args, use_reentrant=False) if USE_CK else b(*args)
    h = m.norm(x)[:, :-1][msk]
    z = F.linear(h.to(m.head.weight.dtype), m.head.weight)
    return F.cross_entropy(c.softcap * torch.tanh(z.float() / c.softcap), ids[:, 1:][msk], reduction="sum")


data = json.load(open(DATA)); L = [len(x["ids"]) for x in data]


def epoch_steps(ep):
    """length buckets: sort by length with a little noise, cut into steps of ~TPS real tokens, shuffle the steps"""
    rnd = random.Random(1000 + ep)
    idx = sorted(range(len(data)), key=lambda i: L[i] * (1 + 0.05 * rnd.random()))
    steps, cur, t = [], [], 0
    for i in idx:
        cur.append(i); t += L[i]
        if t >= TPS: steps.append(cur); cur, t = [], 0
    if cur: steps.append(cur)
    rnd.shuffle(steps); return steps


plan = [s for ep in range(EPOCHS) for s in epoch_steps(ep)][:MAXS]
steps = len(plan)
opt = torch.optim.AdamW(lp, lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
sched = lambda s: LR * min(1, (s + 1 - START) / (10 if START else WARM)) * (MIN_LR + (1 - MIN_LR) * 0.5 * (1 + math.cos(math.pi * s / steps)))


def split_ranks(ix):
    """longest-first greedy: each rank gets about the same number of tokens"""
    load, parts = [0] * WS, [[] for _ in range(WS)]
    for i in sorted(ix, key=lambda i: -L[i]):
        r = min(range(WS), key=lambda r: load[r]); parts[r].append(i); load[r] += L[i]
    return parts[RK]


def micro(ix):
    ix = sorted(ix, key=lambda i: -L[i]); out, cur = [], []
    for i in ix:
        if cur and L[cur[0]] * (len(cur) + 1) > TOK: out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    return out


def save_lora(path): torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, path)


log = open(f"{OUT}/train_log.jsonl", "a") if RK == 0 else None; t0 = time.time(); real = torch.zeros(1, device="cuda")
for s in range(START, steps):
    for g in opt.param_groups: g["lr"] = sched(s)
    ix = plan[s]; nall = sum(sum(data[i]["mask"][1:]) for i in ix)
    tot = torch.zeros(2, device="cuda"); byk = {}
    for mb in micro(split_ranks(ix)):
        T = max(L[i] for i in mb)
        if T >= flex_patch.MIN_T: T = flex_patch.pad_len(T)
        ids = torch.tensor([data[i]["ids"] + [0] * (T - L[i]) for i in mb], device="cuda")
        msk = torch.tensor([data[i]["mask"] + [0] * (T - L[i]) for i in mb], device="cuda")[:, 1:].bool()
        l = loss_sum(ids, msk); (l / nall).backward()
        tot[0] += l.detach(); tot[1] += msk.sum(); real += sum(L[i] for i in mb)
        for i in mb: byk.setdefault(data[i]["kind"], 0); byk[data[i]["kind"]] += 1
    o = 0
    for p in lp:
        n = p.numel(); flat[o:o + n].copy_(p.grad.reshape(-1) if p.grad is not None else torch.zeros(n, device="cuda")); o += n
    dist.all_reduce(flat); dist.all_reduce(tot)
    o = 0
    for p in lp:
        n = p.numel(); p.grad = flat[o:o + n].view_as(p).clone(); o += n
    gn = torch.nn.utils.clip_grad_norm_(lp, 1.0).item(); opt.step(); opt.zero_grad(set_to_none=True)
    if RK == 0:
        el = time.time() - t0
        rec = dict(step=s, steps=steps, loss=round((tot[0] / tot[1]).item(), 4), gnorm=round(gn, 3), lr=sched(s), sec=round(el),
                   tok_s_all=round(real.item() * WS / max(el, 1e-6)), eta_min=round(el / (s + 1 - START) * (steps - s - 1) / 60, 1))
        log.write(json.dumps(rec) + "\n"); log.flush()
        if s % 10 == 0 or s == steps - 1: print("STEP", json.dumps(rec), flush=True)
        if SAVE_EVERY and s and s % SAVE_EVERY == 0: save_lora(f"{OUT}/lora_step{s}.pt")
dist.barrier()
if RK == 0:
    save_lora(f"{OUT}/lora.pt")
    sd = dict(torch.load(CK, map_location="cpu", mmap=True, weights_only=False)["model"]); n_m = 0
    for n, mod in targets:
        lo = mod.parametrizations.weight[0]; key = n + ".weight"
        if key not in sd: raise SystemExit("missing key " + key)
        w = sd[key]; sd[key] = (w.float() + (lo.B @ lo.A).float().cpu() * (ALPHA / R)).to(w.dtype); n_m += 1
    torch.save({"model": sd}, f"{OUT}/merged.pt")
    print("MERGED", n_m, "weights ->", f"{OUT}/merged.pt", "total", round(time.time() - t0), "s", flush=True)
dist.barrier(); dist.destroy_process_group()
