#!/usr/bin/env python3
"""train_think.py (RTX PRO 6000, 2026-12-18): supervised fine-tuning of Odyssey 15B into a "thinking" chat model on one 96 GB GPU.

2026-12-18: build the best reasoning ("thinking") version of the best checkpoint, on the PRO 6000 only.
* Model: the evaluation port (model_np2) with every Triton fast path off (the PyTorch paths have gradients); MoE through batched
  matrix products (<= 8,192 tokens per micro-batch keeps it on that path).
* Trained: attention (q/gate, k/v, output, q/k norms, value-residual weight), all RMSNorms, the shared experts, the two dense
  layers and the tied embedding (about 1.5B parameters). Frozen: the 80 routed experts per layer and the router (most of the
  model's knowledge; keeps memory within one GPU). fp32 master copies + AdamW; bf16 weights for compute; activation checkpointing
  per layer.
* Data: pre-tokenised JSON lines {"ids": [...], "mask": [...]} (mask 1 = assistant token that is trained). One example per row,
  rows grouped by length into micro-batches of <= MICRO_TOK tokens; STEP_TOK tokens per optimiser step.
* The two think tokens (<|think|> 7, <|/think|> 8) never occurred in pretraining; their embeddings start from the mean embedding
  of a short phrase ("Let me think step by step." / "So the final answer is").
Logs JSON lines to OUT/log.jsonl; saves {"model": state_dict} every SAVE steps (keeps the last two) and at the end."""
import argparse, json, math, os, random, sys, time
os.environ.update(EPODE_MODEL_DIR="/opt/flag_eval/model_np2", EPODE_FUSED_PREFILL="0", EPODE_FUSED_STEP="0", EPODE_MOE_FUSED="0",
                  EPODE_FAST_GEN="0", EPODE_MOE_TGROUPED="0", EPODE_MOE_GROUPED="0", EPODE_FUSED_ATTN="0")
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--emb-lr", type=float, default=5e-6)
ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--step-tok", type=int, default=131072)
ap.add_argument("--micro-tok", type=int, default=8192); ap.add_argument("--warmup", type=int, default=30)
ap.add_argument("--think-lr", type=float, default=1e-4); ap.add_argument("--save", type=int, default=200); ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed)
LOG = open(f"{a.out}/log.jsonl", "a")
def log(**k): LOG.write(json.dumps(dict(time=round(time.time(), 1), **k)) + "\n"); LOG.flush(); print(json.dumps(k), flush=True)

# ---------------------------------------------------------------- model
m = build(a.ckpt, "/opt/flag_eval/full_C.json"); m.train()
for b in m.blocks:                                               # activation checkpointing per layer
    b._fwd = b.forward
    b.forward = (lambda bb: (lambda *xs: checkpoint(bb._fwd, *xs, use_reentrant=False)))(b)
# 12-18 speed-up (opt-in): /opt/think/train_override.json {"no_ckpt_layers": "auto"} lets the first N layers skip activation
# checkpointing (no recompute in the backward pass). N is chosen before training by a memory probe on the largest micro-batches
# (with room for the AdamW states, which only appear at the first optimiser step); an out-of-memory error during training puts
# more layers back on checkpointing and repeats that micro-batch. Without the file nothing changes.
def set_ckpt(n_plain):
    for i, b in enumerate(m.blocks):
        b.forward = b._fwd if i < n_plain else (lambda bb: (lambda *xs: checkpoint(bb._fwd, *xs, use_reentrant=False)))(b)
OVR = {}
if os.path.exists("/opt/think/train_override.json"):
    try: OVR = json.load(open("/opt/think/train_override.json"))
    except Exception: OVR = {}
PLAIN = 0
def trainable(n):
    return (".attn." in n or n.endswith(".n1.weight") or n.endswith(".n2.weight") or n == "norm.weight" or ".ffn.shared." in n
            or n.endswith(".ffn.w13.weight") or n.endswith(".ffn.w2.weight") or n == "emb.weight")
groups = {"main": [], "emb": []}
for n, p in m.named_parameters():
    p.requires_grad_(trainable(n))
    if p.requires_grad: groups["emb" if n == "emb.weight" else "main"].append((n, p))
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
with torch.no_grad():
    # the two think tokens start at the centroid of all embeddings (scaled to the mean row norm): with tied input/output
    # embeddings a phrase-mean init made <|/think|> score like " is" / " final", and greedy decoding never closed the thinking
    E = m.emb.weight; Ef = E.float(); c = Ef[16:].mean(0); c = c / c.norm() * Ef[16:].norm(dim=1).mean()
    E[7] = c.to(E.dtype); E[8] = (-c).to(E.dtype) if False else c.to(E.dtype)
masters = []
for g, lst in groups.items():
    for n, p in lst:
        mp = p.detach().float().clone().requires_grad_(False); mp.grad = torch.zeros_like(mp); masters.append((g, n, p, mp))
EMB = next(mp for g, n, p, mp in masters if g == "emb")
TK = EMB[7:9].clone(); TK.grad = torch.zeros_like(TK)          # think-token rows: own master copy and learning rate
opt = torch.optim.AdamW([{"params": [mp for g, _, _, mp in masters if g == "main"], "lr": a.lr, "weight_decay": 0.01},
                         {"params": [mp for g, _, _, mp in masters if g == "emb"], "lr": a.emb_lr, "weight_decay": 0.0},
                         {"params": [TK], "lr": a.think_lr, "weight_decay": 0.0}],
                        betas=(0.9, 0.95), eps=1e-8)
base_lr = [a.lr, a.emb_lr, a.think_lr]
n_train = sum(mp.numel() for *_, mp in masters)
log(event="start", think_lr=a.think_lr, ckpt=a.ckpt, data=a.data, trainable_params=n_train, lr=a.lr, emb_lr=a.emb_lr, step_tok=a.step_tok, micro_tok=a.micro_tok)

# ---------------------------------------------------------------- data
rows = [json.loads(l) for l in open(a.data)]
rows = [r for r in rows if 8 <= len(r["ids"]) <= 4096 and sum(r["mask"]) > 0]
def micro_batches(rs):
    rs = sorted(rs, key=lambda r: len(r["ids"])); out, cur, mx = [], [], 0
    for r in rs:
        L = len(r["ids"])
        if cur and max(mx, L) * (len(cur) + 1) > a.micro_tok:
            out.append(cur); cur, mx = [], 0
        cur.append(r); mx = max(mx, L)
    if cur: out.append(cur)
    random.shuffle(out); return out
def tensors(batch):
    L = max(len(r["ids"]) for r in batch); B = len(batch)
    ids = torch.zeros(B, L, dtype=torch.long); am = torch.zeros(B, L, dtype=torch.long); lab = torch.full((B, L), -100, dtype=torch.long)
    for i, r in enumerate(batch):
        n = len(r["ids"]); ids[i, :n] = torch.tensor(r["ids"]); am[i, :n] = 1
        t = torch.tensor(r["ids"][1:] + [0]); mk = torch.tensor(r["mask"][1:] + [0], dtype=torch.bool)
        lab[i, :n] = torch.where(mk, t, torch.full_like(t, -100))
    return ids.cuda(), am.cuda(), lab.cuda()
tot_tok = sum(len(r["ids"]) for r in rows)
total_steps = int(a.epochs * tot_tok / a.step_tok)
if a.max_steps: total_steps = min(total_steps, a.max_steps)
log(event="data", rows=len(rows), tokens=tot_tok, trained_tokens=sum(sum(r["mask"]) for r in rows), steps=total_steps)

# ---------------------------------------------------------------- activation-checkpointing plan (opt-in, see set_ckpt)
def fwd_bwd(batch):
    ids, am, lab = tensors(batch)
    logits = m(input_ids=ids).logits.float()
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), lab.view(-1), ignore_index=-100, reduction="sum")
    (loss / a.step_tok * 1000.0).backward()                                   # scaled sum; normalised below
    return int(am.sum()), float(loss), int((lab != -100).sum())
def drop_grads():
    for p in m.parameters(): p.grad = None
if OVR.get("no_ckpt_layers"):
    _rs = random.getstate()                                                    # the probe must not change the data order
    try:
        allmb = micro_batches(rows)
        probes = [max(allmb, key=lambda b: len(b) * max(len(r["ids"]) for r in b)), max(allmb, key=lambda b: max(len(r["ids"]) for r in b))]
        nl = len(m.blocks); cands = [nl] + [x for x in OVR.get("try", [20, 16, 12, 8, 4]) if x < nl]
        # AdamW exp_avg + exp_avg_sq (fp32, 2 x 4 bytes per trainable parameter) are allocated only at the first step
        lim = (float(OVR.get("gpu_gb", 94.0)) - float(OVR.get("margin_gb", 6.0))) * 2**30 - 8 * n_train
        for n in cands:
            set_ckpt(n); ok = True; peaks = []
            for pb in probes:
                drop_grads(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                try: fwd_bwd(pb); peaks.append(torch.cuda.max_memory_allocated())
                except torch.cuda.OutOfMemoryError: ok = False
                drop_grads(); torch.cuda.empty_cache()
                if not ok or peaks[-1] > lim: ok = False; break
            log(event="ckpt_probe", no_ckpt_layers=n, ok=ok, peaks_gb=[round(x / 2**30, 1) for x in peaks], limit_gb=round(lim / 2**30, 1))
            if ok: PLAIN = n; break
    except Exception as e:
        PLAIN = 0; drop_grads(); torch.cuda.empty_cache(); log(event="ckpt_probe_error", err=repr(e)[:300])
    random.setstate(_rs)
    set_ckpt(PLAIN); drop_grads(); torch.cuda.reset_peak_memory_stats(); log(event="ckpt_plan", no_ckpt_layers=PLAIN, layers=len(m.blocks))

# ---------------------------------------------------------------- loop
def lr_at(s):
    if s < a.warmup: return (s + 1) / a.warmup
    pr = (s - a.warmup) / max(1, total_steps - a.warmup); return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, pr)))
step, epoch, t0, saved = 0, 0, time.time(), []
mbs = micro_batches(rows); mi = 0
while step < total_steps:
    acc_tok = acc_loss = acc_n = 0; tstep = time.time()
    while acc_tok < a.step_tok:
        if mi >= len(mbs): mbs = micro_batches(rows); mi = 0; epoch += 1
        try:
            n_tok, f_loss, n_lab = fwd_bwd(mbs[mi])
        except torch.cuda.OutOfMemoryError:
            drop_grads(); torch.cuda.empty_cache()           # this micro-batch's partial gradients are discarded (not yet in the masters)
            if PLAIN == 0: raise
            PLAIN = max(0, PLAIN - 6); set_ckpt(PLAIN); log(event="oom_fallback", step=step, no_ckpt_layers=PLAIN); continue
        mi += 1
        for g, _, p, mp in masters:
            if p.grad is not None:
                if g == "emb": TK.grad.add_(p.grad[7:9].float())
                mp.grad.add_(p.grad.float()); p.grad = None
        acc_tok += n_tok; acc_loss += f_loss; acc_n += n_lab
    scale = a.step_tok / 1000.0 / max(1, acc_n)                                      # -> mean loss over trained tokens
    EMB.grad[7:9].zero_()
    for *_, mp in masters: mp.grad.mul_(scale)
    TK.grad.mul_(scale)
    gn = float(torch.nn.utils.clip_grad_norm_([mp for *_, mp in masters] + [TK], 1.0))
    f = lr_at(step)
    for pg, bl in zip(opt.param_groups, base_lr): pg["lr"] = bl * f
    opt.step()
    with torch.no_grad():
        EMB[7:9] = TK
        for _, _, p, mp in masters: p.copy_(mp.to(p.dtype)); mp.grad.zero_()
        TK.grad.zero_()
    step += 1
    dt = time.time() - tstep
    log(step=step, loss=round(acc_loss / max(1, acc_n), 4), gnorm=round(gn, 3), lr=round(a.lr * f, 8), tok=acc_tok, trained_tok=acc_n,
        tok_s=round(acc_tok / dt), epoch=epoch, mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    if step % a.save == 0 or step == total_steps:
        path = f"{a.out}/step_{step:05d}.pt"
        sd = {k: v.detach().to("cpu") for k, v in m.state_dict().items()}
        torch.save({"model": sd}, path + ".tmp"); os.replace(path + ".tmp", path); saved.append(path); log(event="saved", path=path)
        while len(saved) > 2:
            old = saved.pop(0)
            if old != path: os.remove(old); log(event="removed_old_save", path=old)
log(event="done", steps=step, seconds=round(time.time() - t0))
