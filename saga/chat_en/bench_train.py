#!/usr/bin/env python3
"""bench_train.py DATA_JSON (A40, one GPU, 2026-12-09): training-throughput variants for the Saga LoRA trainer, same batches for all.
Variants (env BENCH="name,name,..."), each STEPS optimizer steps of TOKENS_PER_STEP real tokens after WARM warm-up steps:
  base      : current trainer: model forward -> full logits, MoE loop/bmm path (EPODE_MOE_GROUPED=0), per-block checkpointing
  grouped   : MoE experts via torch._grouped_mm (autograd), else as base
  headmask  : + LM head / softcap / CE only on supervised positions (hidden states from the blocks, no full logits)
  nockpt    : + no activation checkpointing
  bucket    : + length-bucketed batches over the whole data (near-zero padding) instead of per-step sorting
Reports tokens/s (real tokens), padding share, peak memory, and the loss of the first step (all variants see the same first batch in the
non-bucket modes, so the losses must agree to bf16 noise; bucket mode is checked separately against base on its own batch)."""
import json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.nn.utils.parametrize as P
from torch.utils.checkpoint import checkpoint
DATA = sys.argv[1]
VARS = os.environ.get("BENCH", "base,grouped,headmask,nockpt,bucket").split(",")
STEPS, WARM, TPS = int(os.environ.get("STEPS", "8")), int(os.environ.get("WARM", "2")), int(os.environ.get("TOKENS_PER_STEP", "24000"))
TOK = int(os.environ.get("TOK_BUDGET", "12288"))
data = json.load(open(DATA)); random.Random(3).shuffle(data); data = data[:6000]
res = {}
for v in VARS:
    os.environ["EPODE_MOE_GROUPED"] = "1" if v != "base" else "0"
    for k in list(sys.modules):
        if k.startswith("modeling_epode") or k == "flag_eval_build": del sys.modules[k]
    sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
    from flag_eval_build import build
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = build("/opt/flag_eval/ckpt/saga_instruct.pt", "/opt/flag_eval/saga_kf7b65.json")
    for p in m.parameters(): p.requires_grad_(False)
    torch.manual_seed(0); R = 64

    class LoRA(nn.Module):
        def __init__(s, w):
            super().__init__(); o, i = w.shape
            s.A = nn.Parameter(torch.randn(R, i, device=w.device) / math.sqrt(i)); s.B = nn.Parameter(torch.zeros(o, R, device=w.device))
        def forward(s, w): return w + ((s.B @ s.A) * 2.0).to(w.dtype)
    for n, mod in m.named_modules():
        if isinstance(mod, nn.Linear) and n.split(".")[-1] in ("wqg", "wkv", "wo", "w13", "w2"): P.register_parametrization(mod, "weight", LoRA(mod.weight))
    lp = [p for p in m.parameters() if p.requires_grad]
    for p in lp:
        if p.dim() == 2 and p.shape[1] == R: p.data.normal_(0, 1e-3)   # make B non-zero so gradients flow everywhere
    ck = v not in ("nockpt", "bucket")   # bucketck: bucketed batches with checkpointing
    c = m.config
    from modeling_epode import _rope

    def hidden(ids):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)[None].expand(B, T)
        mg, ml = m._masks(None, B, T, 0, ids.device)
        inv = _rope(c, c.rope_theta, ids.device); inv_g = _rope(c, c.rope_theta_global or c.rope_theta, ids.device)
        x = m.emb(ids).float() * (c.d ** .5); v1 = None
        for b in m.blocks:
            args = (x, pos, inv_g if b.is_global else inv, mg if b.is_global else ml, v1, None)
            x, v1 = checkpoint(b.forward, *args, use_reentrant=False) if ck else b(*args)
        return m.norm(x)

    def loss_of(mb, nall):
        L = max(len(x["ids"]) for x in mb)
        ids = torch.tensor([x["ids"] + [0] * (L - len(x["ids"])) for x in mb], device="cuda")
        msk = torch.tensor([x["mask"] + [0] * (L - len(x["mask"])) for x in mb], device="cuda")[:, 1:].bool()
        if v in ("base", "grouped"):
            if ck:
                for b in m.blocks:
                    if not hasattr(b, "_f0"):
                        b._f0 = b.forward; b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(b._f0)
            logits = m(input_ids=ids).logits[:, :-1]
            l = F.cross_entropy(logits[msk].float(), ids[:, 1:][msk], reduction="sum")
        else:
            h = hidden(ids)[:, :-1][msk]
            z = F.linear(h.to(m.head.weight.dtype), m.head.weight)
            lg = c.softcap * torch.tanh(z.float() / c.softcap)
            l = F.cross_entropy(lg, ids[:, 1:][msk], reduction="sum")
        (l / nall).backward()
        return l.item(), L * len(mb)

    def batches():
        if v in ("bucket", "bucketck"):
            idx = sorted(range(len(data)), key=lambda i: len(data[i]["ids"]))
            groups, cur, t = [], [], 0
            for i in idx:
                cur.append(data[i]); t += len(data[i]["ids"])
                if t >= TPS: groups.append(cur); cur, t = [], 0
            random.Random(5).shuffle(groups); return groups
        groups, cur, t = [], [], 0
        for x in data:
            cur.append(x); t += len(x["ids"])
            if t >= TPS: groups.append(cur); cur, t = [], 0
        return groups

    def micro(batch):
        batch = sorted(batch, key=lambda x: -len(x["ids"])); out, cur = [], []
        for x in batch:
            L = len((cur or [x])[0]["ids"])
            if cur and L * (len(cur) + 1) > TOK: out.append(cur); cur = []
            cur.append(x)
        if cur: out.append(cur)
        return out
    opt = torch.optim.AdamW(lp, lr=1e-5)
    G = batches(); real = padded = 0; first = None; t0 = None
    for s in range(WARM + STEPS):
        if s == WARM: torch.cuda.synchronize(); t0 = time.time(); real = padded = 0
        b = G[s]; nall = sum(sum(x["mask"][1:]) for x in b); tot = 0
        for mb in micro(b):
            l, pt = loss_of(mb, nall); tot += l; padded += pt; real += sum(len(x["ids"]) for x in mb)
        opt.step(); opt.zero_grad(set_to_none=True)
        if s == 0: first = tot / nall
    torch.cuda.synchronize(); dt = time.time() - t0
    res[v] = dict(tok_s=round(real / dt), pad_share=round(1 - real / padded, 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                  first_loss=round(first, 4))
    print("BENCH", v, json.dumps(res[v]), flush=True)
    del m, opt, lp; torch.cuda.empty_cache()
print("BENCH_ALL", json.dumps(res), flush=True)
