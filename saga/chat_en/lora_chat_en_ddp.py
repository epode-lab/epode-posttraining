#!/usr/bin/env python3
"""lora_chat_en_ddp.py DATA_JSON OUT_DIR  (torchrun, A40 x N, 2026-12-09): multi-GPU LoRA finetune of Saga-7B-Instruct (v2: chat + tools + IF).
= lora_chat_en.py spread over all GPUs: every rank holds the frozen bf16 model + the same LoRA (identical init, broadcast from rank 0);
each optimizer step takes SEQ_PER_STEP conversations, rank r trains on every N-th of them (length-sorted, packed into right-padded
micro-batches of <= TOK_BUDGET tokens); the loss is normalised by the step's global count of supervised tokens, so after an all-reduce
SUM of the LoRA gradients every rank holds the exact full-batch gradient. Clip 1.0, AdamW, warmup 30 steps + cosine, EPOCHS passes.
LoRA rank R (alpha = 2R) on attention wqg/wkv/wo and dense + shared-expert MLP w13/w2; routers / routed experts / biases frozen.
Rank 0 writes train_log.jsonl, lora.pt (also every SAVE_EVERY steps) and the merged checkpoint OUT_DIR/merged.pt ({"model": sd})."""
import json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
import torch.nn.utils.parametrize as P
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, "/opt/flag_eval"); from flag_eval_build import build
DATA, OUT = sys.argv[1], sys.argv[2]
dist.init_process_group("nccl"); RK, WS = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
CK, CFG = os.environ.get("BASE_CK", "/opt/flag_eval/ckpt/saga_instruct.pt"), "/opt/flag_eval/saga_kf7b65.json"
R = int(os.environ.get("LORA_R", "64")); ALPHA = 2 * R
LR = float(os.environ.get("LR", "1e-4")); SEQ = int(os.environ.get("SEQ_PER_STEP", "64")); TOK = int(os.environ.get("TOK_BUDGET", "12288"))
EPOCHS = int(os.environ.get("EPOCHS", "2")); SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "200")); MAXS = int(os.environ.get("MAX_STEPS", "1000000000"))
os.makedirs(OUT, exist_ok=True)
m = build(CK, CFG)
for p in m.parameters(): p.requires_grad_(False)
torch.manual_seed(0)


class LoRA(nn.Module):
    def __init__(s, w):
        super().__init__(); o, i = w.shape
        s.A = nn.Parameter(torch.randn(R, i, device=w.device) / math.sqrt(i)); s.B = nn.Parameter(torch.zeros(o, R, device=w.device))

    def forward(s, w): return w + ((s.B @ s.A) * (ALPHA / R)).to(w.dtype)


targets = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and n.split(".")[-1] in ("wqg", "wkv", "wo", "w13", "w2")
           and ".experts" not in n]
for n, mod in targets: P.register_parametrization(mod, "weight", LoRA(mod.weight))
lp = [p for p in m.parameters() if p.requires_grad]
for p in lp: dist.broadcast(p.data, 0)
if RK == 0: print("LORA modules", len(targets), "rank", R, "params", sum(p.numel() for p in lp), "LR", LR, "world", WS, flush=True)
for b in m.blocks:
    f = b.forward
    b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(f)
m.train()

data = json.load(open(DATA))
order = []
for ep in range(EPOCHS):
    d = list(range(len(data))); random.Random(100 + ep).shuffle(d); order += d
steps = min(MAXS, len(order) // SEQ)
opt = torch.optim.AdamW(lp, lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
sched = lambda s: LR * min(1, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * s / steps))


def micro_batches(batch):
    batch = sorted(batch, key=lambda x: -len(x["ids"])); out, cur = [], []
    for x in batch:
        L = len((cur or [x])[0]["ids"])
        if cur and L * (len(cur) + 1) > TOK: out.append(cur); cur = []
        cur.append(x)
    if cur: out.append(cur)
    return out


def save_lora(path):
    torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, path)


log = open(f"{OUT}/train_log.jsonl", "a") if RK == 0 else None; t0 = time.time(); seen = 0
for s in range(steps):
    for g in opt.param_groups: g["lr"] = sched(s)
    batch = [data[i] for i in order[s * SEQ:(s + 1) * SEQ]]
    nall = sum(sum(x["mask"][1:]) for x in batch); mine = batch[RK::WS]
    tot = torch.zeros(2, device="cuda"); byk = {}
    for mb in micro_batches(mine):
        L = max(len(x["ids"]) for x in mb)
        ids = torch.tensor([x["ids"] + [0] * (L - len(x["ids"])) for x in mb], device="cuda")
        msk = torch.tensor([x["mask"] + [0] * (L - len(x["mask"])) for x in mb], device="cuda")[:, 1:].bool()
        logits = m(input_ids=ids).logits[:, :-1]
        l_tok = F.cross_entropy(logits[msk].float(), ids[:, 1:][msk], reduction="none")
        (l_tok.sum() / nall).backward(); tot[0] += l_tok.sum().detach(); tot[1] += l_tok.numel()
        off = 0
        for j, x in enumerate(mb):
            n = int(msk[j].sum()); byk.setdefault(x["kind"], []).append(l_tok[off:off + n].mean().item() if n else 0.0); off += n
        seen += sum(len(x["ids"]) for x in mb)
    for p in lp:
        if p.grad is None: p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    dist.all_reduce(tot)
    gn = torch.nn.utils.clip_grad_norm_(lp, 1.0).item(); opt.step(); opt.zero_grad(set_to_none=True)
    if RK == 0:
        rec = dict(step=s, steps=steps, loss=round((tot[0] / tot[1]).item(), 4), gnorm=round(gn, 3), lr=sched(s), sec=round(time.time() - t0),
                   tok_per_s_rank0=round(seen / max(1, time.time() - t0)), by_kind_rank0={k: round(sum(v) / len(v), 4) for k, v in byk.items()})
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
