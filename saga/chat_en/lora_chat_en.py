#!/usr/bin/env python3
"""lora_chat_en.py DATA_JSON OUT_DIR [MAX_STEPS]  (A40, 2026-12-09): LoRA finetune of Saga-7B-Instruct for English chat.
Base = /opt/flag_eval/ckpt/saga_instruct.pt (converted from the release safetensors by to_pt.py), frozen bf16, HF port with pure-torch
paths. LoRA r16 / alpha 32 on attention wqg/wkv/wo and on the dense + shared-expert MLP w13/w2 (routers, routed experts and balancing
biases untouched), same targets as the 12-08 probe. Assistant-only loss (mask from build_chat_en.py).
Speed: each optimizer step takes SEQ_PER_STEP conversations; they are sorted by length and packed into right-padded micro-batches of
at most TOK_BUDGET tokens (causal attention, so right padding never affects real tokens; padded positions carry no loss).
AdamW lr LR with 20-step warmup and cosine decay, 1 epoch, activation checkpointing per block.
Writes lora.pt + train_log.jsonl, then OUT_DIR/merged.pt in the eval checkpoint format ({"model": state_dict})."""
import json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.nn.utils.parametrize as P
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, "/opt/flag_eval"); from flag_eval_build import build
DATA, OUT = sys.argv[1], sys.argv[2]; MAXS = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
CK, CFG = "/opt/flag_eval/ckpt/saga_instruct.pt", "/opt/flag_eval/saga_kf7b65.json"
R, ALPHA = 16, 32
LR = float(os.environ.get("LR", "1e-4")); SEQ_PER_STEP = int(os.environ.get("SEQ_PER_STEP", "32"))
TOK_BUDGET = int(os.environ.get("TOK_BUDGET", "12288"))
os.makedirs(OUT, exist_ok=True)
m = build(CK, CFG)
for p in m.parameters(): p.requires_grad_(False)


class LoRA(nn.Module):
    def __init__(s, w):
        super().__init__(); o, i = w.shape
        s.A = nn.Parameter(torch.randn(R, i, device=w.device) / math.sqrt(i)); s.B = nn.Parameter(torch.zeros(o, R, device=w.device))

    def forward(s, w): return w + ((s.B @ s.A) * (ALPHA / R)).to(w.dtype)


targets = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and n.split(".")[-1] in ("wqg", "wkv", "wo", "w13", "w2")
           and ".experts" not in n]
for n, mod in targets: P.register_parametrization(mod, "weight", LoRA(mod.weight))
lp = [p for p in m.parameters() if p.requires_grad]
print("LORA modules", len(targets), "params", sum(p.numel() for p in lp), "LR", LR, flush=True)
for b in m.blocks:
    f = b.forward
    b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(f)
m.train()

data = json.load(open(DATA)); random.Random(1).shuffle(data)
steps = min(MAXS, len(data) // SEQ_PER_STEP)
opt = torch.optim.AdamW(lp, lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
sched = lambda s: LR * min(1, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / steps))


def micro_batches(batch):
    batch = sorted(batch, key=lambda x: -len(x["ids"])); out, cur = [], []
    for x in batch:
        L = len((cur or [x])[0]["ids"])   # longest in the current group (sorted, so the first)
        if cur and L * (len(cur) + 1) > TOK_BUDGET: out.append(cur); cur = []
        cur.append(x)
    if cur: out.append(cur)
    return out


log = open(f"{OUT}/train_log.jsonl", "a"); t0 = time.time(); seen = 0
for s in range(steps):
    for g in opt.param_groups: g["lr"] = sched(s)
    batch = data[s * SEQ_PER_STEP:(s + 1) * SEQ_PER_STEP]
    nall = sum(sum(x["mask"][1:]) for x in batch); tot, byk = 0.0, {}
    for mb in micro_batches(batch):
        L = max(len(x["ids"]) for x in mb)
        ids = torch.tensor([x["ids"] + [0] * (L - len(x["ids"])) for x in mb], device="cuda")
        msk = torch.tensor([x["mask"] + [0] * (L - len(x["mask"])) for x in mb], device="cuda")[:, 1:].bool()
        logits = m(input_ids=ids).logits[:, :-1]
        tgt = ids[:, 1:]
        l_tok = F.cross_entropy(logits[msk].float(), tgt[msk], reduction="none")
        (l_tok.sum() / nall).backward(); tot += l_tok.sum().item()
        off = 0
        for j, x in enumerate(mb):
            n = int(msk[j].sum()); byk.setdefault(x["kind"], []).append(l_tok[off:off + n].mean().item() if n else 0.0); off += n
        seen += sum(len(x["ids"]) for x in mb)
    gn = torch.nn.utils.clip_grad_norm_(lp, 1.0).item(); opt.step(); opt.zero_grad(set_to_none=True)
    rec = dict(step=s, loss=round(tot / nall, 4), gnorm=round(gn, 3), lr=sched(s), sec=round(time.time() - t0),
               tok_per_s=round(seen / max(1, time.time() - t0)), by_kind={k: round(sum(v) / len(v), 4) for k, v in byk.items()})
    log.write(json.dumps(rec) + "\n"); log.flush()
    if s % 10 == 0 or s == steps - 1: print("STEP", json.dumps(rec), flush=True)
torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, f"{OUT}/lora.pt")
if os.environ.get("NOMERGE"): sys.exit(0)
sd_full = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
sd = dict(sd_full["model"]); n_m = 0
for n, mod in targets:
    lo = mod.parametrizations.weight[0]; key = n + ".weight"
    if key not in sd: raise SystemExit("missing key " + key)
    w = sd[key]; sd[key] = (w.float() + (lo.B @ lo.A).float().cpu() * (ALPHA / R)).to(w.dtype); n_m += 1
torch.save({"model": sd}, f"{OUT}/merged.pt")
print("MERGED", n_m, "weights ->", f"{OUT}/merged.pt", "total", round(time.time() - t0), "s", flush=True)
