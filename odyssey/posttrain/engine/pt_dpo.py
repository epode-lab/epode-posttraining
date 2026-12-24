#!/usr/bin/env python3
"""pt_dpo.py: preference training (DPO) of Odyssey 15B with PTEngine.

Pairs: jsonl rows {"id", "prompt" or "messages" (context ending with the user), "chosen", "rejected"} (texts). Rendered in the Odyssey chat layout;
the chosen reply ends with the end token; a rejected reply longer than rej_max tokens is cut (no end token: it did not stop).
Loss per pair: -log sigmoid(beta * [(lp_c - ref_c) - (lp_r - ref_r)]), lp = log-probability of the reply given the context, ref = the same under
the starting weights (computed once). Its gradient is a weighted next-token gradient: weight +s on the chosen reply tokens and -s on the rejected
ones, s = beta * sigmoid(-beta * delta), so each micro-batch is one forward pass (to get s) and one weighted training pass.
sft_alpha > 0 adds alpha x plain cross-entropy on the chosen reply (keeps the chosen behaviour anchored).
"""
import json, math, os, random, time
import numpy as np, torch

DEFAULTS = dict(groups="attn,norm,shared,dense,emb", lr=5e-6, lr_mult={}, beta=0.1, sft_alpha=0.0, warmup_ratio=0.1, min_lr_ratio=0.1, epochs=1, max_steps=0, micro_tokens=9000,
                step_pairs=64, max_len=1536, rej_max=400, seed=1222, clip=1.0, beta1=0.9, beta2=0.95, log_every=5)


def load_pairs(path, R, max_len, rej_max):
    from ody_chat import ASSISTANT, END
    out = []
    for l in open(path):
        p = json.loads(l); msgs = p.get("messages") or [{"role": "user", "content": p["prompt"]}]
        ctx = R.prompt(msgs); c = R.enc("\n" + R.clean(p["chosen"])) + [END]; r = R.enc("\n" + R.clean(p["rejected"]))
        r = r[:rej_max] if len(r) > rej_max else r + [END]
        if len(ctx) + max(len(c), len(r)) <= max_len and len(c) > 1 and len(r) > 1: out.append((np.asarray(ctx), np.asarray(c), np.asarray(r)))
    return out


def tensors(pairs, idx, dev):
    """One tensor with the chosen rows first, then the rejected rows; mask on the reply tokens."""
    seqs = [np.concatenate([pairs[i][0], pairs[i][1]]) for i in idx] + [np.concatenate([pairs[i][0], pairs[i][2]]) for i in idx]
    nctx = [len(pairs[i][0]) for i in idx] * 2
    T = max(len(s) for s in seqs); T = T if T <= 1024 else (T + 255) // 256 * 256
    x = np.zeros((len(seqs), T), dtype=np.int64); w = np.zeros((len(seqs), T - 1), dtype=np.float32)
    for k, s in enumerate(seqs):
        x[k, :len(s)] = s; w[k, nctx[k] - 1:len(s) - 1] = 1.0
    return torch.from_numpy(x).to(dev), torch.from_numpy(w).to(dev)


def row_nll(eng, x, w):
    eng.keep_nll = []; eng.step(x, w, denom=1.0, backward=False); nll = torch.cat(eng.keep_nll).float(); eng.keep_nll = None
    rows = w.reshape(-1).nonzero().squeeze(1) // w.size(1)
    return torch.zeros(x.size(0), device=x.device).index_add_(0, rows, nll)


def micro_batches(pairs, micro_tokens, seed, epoch):
    rng = random.Random(seed * 1000 + epoch); idx = list(range(len(pairs))); rng.shuffle(idx); out = []
    for c in range(0, len(idx), 2048):
        chunk = sorted(idx[c:c + 2048], key=lambda i: len(pairs[i][0]) + max(len(pairs[i][1]), len(pairs[i][2]))); cur, tmax = [], 0
        for i in chunk:
            t = max(tmax, len(pairs[i][0]) + max(len(pairs[i][1]), len(pairs[i][2])))
            if cur and t * 2 * (len(cur) + 1) > micro_tokens: out.append(cur); cur, t = [], len(pairs[i][0]) + max(len(pairs[i][1]), len(pairs[i][2]))
            cur.append(i); tmax = t
        if cur: out.append(cur)
    rng.shuffle(out); return out


def train(cfg, model, eng, R):
    from pt_opt import CompactAdamW
    cfg = {**DEFAULTS, **cfg}; out = cfg["out"]; os.makedirs(out, exist_ok=True); dev = next(model.parameters()).device; beta = cfg["beta"]
    json.dump(cfg, open(os.path.join(out, "run_config.json"), "w"), indent=1)
    pairs = load_pairs(cfg["pairs"], R, cfg["max_len"], cfg["rej_max"]); lf = open(os.path.join(out, "log.jsonl"), "a")
    def rec(**k):
        lf.write(json.dumps(k) + "\n"); lf.flush()
    t0 = time.time(); ref = torch.zeros(len(pairs), 2, device=dev)                 # reference log-probabilities under the starting weights
    for b in micro_batches(pairs, cfg["micro_tokens"], 0, 0):
        x, w = tensors(pairs, b, dev); n = row_nll(eng, x, w); ref[torch.as_tensor(b, device=dev)] = -torch.stack([n[:len(b)], n[len(b):]], 1)
    rec(event="start", pairs=len(pairs), ref_seconds=round(time.time() - t0, 1), ref_chosen=round(float(ref[:, 0].mean()), 3), ref_rejected=round(float(ref[:, 1].mean()), 3),
        ref_prefers_chosen=round(float((ref[:, 0] > ref[:, 1]).float().mean()), 4))
    from pt_engine import lr_mult_exact
    opt = CompactAdamW(model, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), lr_mult=cfg["lr_mult"], named=eng.named, lr_exact=lr_mult_exact(eng.named, cfg.get("lr_mult_group")))
    plan = []
    for ep in range(cfg["epochs"]):
        cur, n = [], 0
        for b in micro_batches(pairs, cfg["micro_tokens"], cfg["seed"], ep):
            cur.append(b); n += len(b)
            if n >= cfg["step_pairs"]: plan.append((cur, n)); cur, n = [], 0
    total = min(len(plan), cfg["max_steps"]) if cfg["max_steps"] else len(plan); warm = max(1, int(total * cfg["warmup_ratio"]))
    if total <= 0:
        raise ValueError(f"no optimizer step to make: {len(pairs)} pairs give no step of {cfg['step_pairs']} pairs")
    def lr_at(s):
        if s < warm: return cfg["lr"] * (s + 1) / warm
        p = (s - warm) / max(1, total - warm); lo = cfg["min_lr_ratio"]; return cfg["lr"] * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))
    t1 = time.time(); ema = None; acc_e = None
    for step, (group, n) in enumerate(plan[:total], 1):
        loss = 0.0; win = 0
        for b in group:
            x, w = tensors(pairs, b, dev); k = len(b); nl = row_nll(eng, x, w); bi = torch.as_tensor(b, device=dev)
            delta = (-nl[:k] - ref[bi, 0]) - (-nl[k:] - ref[bi, 1]); s = beta * torch.sigmoid(-beta * delta)
            loss += float(-torch.nn.functional.logsigmoid(beta * delta).sum()) / n; win += int((delta > 0).sum())
            ww = torch.cat([s + cfg["sft_alpha"], -s])[:, None] * w
            eng.step(x, ww, denom=float(n))
        if not math.isfinite(loss): rec(event="nan", step=step); raise RuntimeError("loss is not finite; no update was made")
        gn = opt.step(lr=lr_at(step - 1), clip=cfg["clip"])            # raises before any change on a NaN gradient
        ema = loss if ema is None else 0.9 * ema + 0.1 * loss; acc_e = win / n if acc_e is None else 0.9 * acc_e + 0.1 * win / n
        if step % cfg["log_every"] == 0 or step == total: rec(event="step", step=step, loss=round(loss, 5), ema=round(ema, 5), improved=round(acc_e, 3), lr=lr_at(step - 1), gnorm=round(gn, 4), pairs=n)
    res = dict(event="done", steps=total, seconds=round(time.time() - t1, 1), pairs=len(pairs), final_ema=ema, improved=acc_e)
    rec(**res); eng.zero_grads(); del opt; torch.cuda.empty_cache()
    return eng, res
