#!/usr/bin/env python3
"""pt_sft.py CONFIG.json: supervised fine-tuning of Odyssey 15B on one GPU with PTEngine (trained subset) + CompactAdamW.

Data: jsonl rows {"ids": [...], "mask": [...]} rendered by data/ody_chat.py (mask 1 on reply tokens and their end token).
Batches: rows of similar length are right-padded into micro-batches of at most `micro_tokens` padded tokens; an optimizer step is as many
micro-batches as it takes to reach `step_tokens` supervised tokens; loss = supervised cross-entropy summed over the step / supervised tokens.
Schedule: linear warm-up, cosine to min_lr_ratio. Output in `out`: log.jsonl, run_config.json, delta.pt (only the trained tensors).
train(cfg, model, eng) can be called from a long-lived process that keeps the 30 GB base model loaded (see pt_runner.py).
"""
import json, math, os, random, sys, time
import numpy as np, torch

DEFAULTS = dict(groups="attn,norm,shared,dense,emb", lr=1e-5, lr_mult={}, warmup_ratio=0.05, min_lr_ratio=0.1, epochs=1, max_steps=0, micro_tokens=11000,
                step_tokens=24000, max_len=2048, seed=1222, clip=1.0, weight_decay=0.0, beta1=0.9, beta2=0.95, dev_every=0, dev_rows=400, log_every=10, init_system=True)


_ROWS = {}                                              # (path, max_len, limit) -> rows, kept for the life of the process


def load_rows(path, max_len, limit=0):
    key = (path, max_len, limit, os.path.getmtime(path))
    if key in _ROWS: return _ROWS[key]
    rows = []                                           # parsed whole first: a file that fails half-way is never cached
    for l in open(path):
        r = json.loads(l)
        if 2 <= len(r["ids"]) <= max_len and sum(r["mask"]) > 0: rows.append((np.asarray(r["ids"], dtype=np.int64), np.asarray(r["mask"], dtype=np.float32)))
        if limit and len(rows) >= limit: break
    _ROWS[key] = rows
    return rows


def pad_len(t, window=1024, sub=256):
    return t if t <= window else (t + sub - 1) // sub * sub


def make_batches(rows, micro_tokens, seed, epoch, shuffle=True):
    """Micro-batches (lists of row indices) of similar length; random order of batches."""
    rng = random.Random(seed * 1000 + epoch); idx = list(range(len(rows)))
    if shuffle: rng.shuffle(idx)
    out = []
    for c in range(0, len(idx), 8192):                               # sort by length inside chunks: little padding, still mixed
        chunk = sorted(idx[c:c + 8192], key=lambda i: len(rows[i][0])); cur, tmax = [], 0
        for i in chunk:
            t = pad_len(max(tmax, len(rows[i][0])))
            if cur and t * (len(cur) + 1) > micro_tokens: out.append(cur); cur, t = [], pad_len(len(rows[i][0]))
            cur.append(i); tmax = t
        if cur: out.append(cur)
    if shuffle: rng.shuffle(out)
    return out


def to_tensors(rows, batch, dev):
    T = pad_len(max(len(rows[i][0]) for i in batch)); x = np.zeros((len(batch), T), dtype=np.int64); w = np.zeros((len(batch), T - 1), dtype=np.float32)
    for k, i in enumerate(batch):
        ids, m = rows[i]; x[k, :len(ids)] = ids; w[k, :len(ids) - 1] = m[1:]
    return torch.from_numpy(x).to(dev), torch.from_numpy(w).to(dev)


def group_steps(rows, batches, step_tokens):
    """Consecutive micro-batches per optimizer step, each with its supervised-token count."""
    steps, cur, sup = [], [], 0
    for b in batches:
        n = int(sum(rows[i][1][1:].sum() for i in b)); cur.append(b); sup += n
        if sup >= step_tokens: steps.append((cur, sup)); cur, sup = [], 0
    if cur and sup >= step_tokens // 2: steps.append((cur, sup))
    return steps


def dev_loss(eng, rows, micro_tokens, dev):
    tot = n = 0
    for b in make_batches(rows, micro_tokens, 0, 0, shuffle=False):
        x, w = to_tensors(rows, b, dev); l, k = eng.step(x, w, denom=1.0, backward=False); tot += l; n += k
    return tot / max(1, n)


def train(cfg, model, eng=None, log=print):
    from pt_engine import PTEngine
    from pt_opt import CompactAdamW
    cfg = {**DEFAULTS, **cfg}; out = cfg["out"]; os.makedirs(out, exist_ok=True); dev = next(model.parameters()).device
    json.dump(cfg, open(os.path.join(out, "run_config.json"), "w"), indent=1)
    rows = load_rows(cfg["train"], cfg["max_len"]); drows = load_rows(cfg["dev"], cfg["max_len"], cfg["dev_rows"]) if cfg.get("dev") else []
    plan = [group_steps(rows, make_batches(rows, cfg["micro_tokens"], cfg["seed"], ep), cfg["step_tokens"]) for ep in range(cfg["epochs"])]
    total = sum(len(p) for p in plan)
    if cfg["max_steps"]: total = min(total, cfg["max_steps"])
    if total <= 0:                       # a run that would end without one update is a mistake, not a result (checked before any allocation)
        raise ValueError(f"no optimizer step to make: {len(rows)} rows with {int(sum(r[1][1:].sum() for r in rows))} supervised tokens "
                         f"give no step of {cfg['step_tokens']} tokens (a last step needs at least half)")
    if eng is None:
        eng = PTEngine(model, tuple(cfg["groups"].split(",")))
        eng.reorder_experts(to_tensors(rows, make_batches(rows, cfg["micro_tokens"], cfg["seed"], 0)[0], dev)[0])
    from pt_engine import lr_mult_exact
    opt = CompactAdamW(model, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), weight_decay=cfg["weight_decay"], lr_mult=cfg["lr_mult"], named=eng.named,
                       lr_exact=lr_mult_exact(eng.named, cfg.get("lr_mult_group")))       # e.g. {"experts": 0.5, "router": 0.1}
    warm = max(1, int(total * cfg["warmup_ratio"]))
    def lr_at(s):
        if s < warm: return cfg["lr"] * (s + 1) / warm
        p = (s - warm) / max(1, total - warm); lo = cfg["min_lr_ratio"]; return cfg["lr"] * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))
    lf = open(os.path.join(out, "log.jsonl"), "a")
    def rec(**k):
        lf.write(json.dumps(k) + "\n"); lf.flush()
    rec(event="start", rows=len(rows), dev_rows=len(drows), steps=total, trained_params=eng.n_train, groups=cfg["groups"], tokens=int(sum(len(r[0]) for r in rows)))
    if drows: rec(event="dev", step=0, loss=round(dev_loss(eng, drows, cfg["micro_tokens"], dev), 5))
    step = 0; t_start = time.time(); seen = sup_seen = 0; ema = None
    for ep in range(cfg["epochs"]):
        for group, sup in plan[ep]:
            if step >= total: break
            t0 = time.time(); loss = 0.0; pad_tok = 0
            for b in group:
                x, w = to_tensors(rows, b, dev); pad_tok += x.numel(); loss += eng.step(x, w, denom=float(sup))[0]
            if not math.isfinite(loss): rec(event="nan", step=step + 1); raise RuntimeError("loss is not finite; no update was made")
            gn = opt.step(lr=lr_at(step), clip=cfg["clip"]); step += 1; seen += pad_tok; sup_seen += sup      # raises before any change on a NaN gradient
            ema = loss if ema is None else 0.9 * ema + 0.1 * loss
            if step % cfg["log_every"] == 0 or step == total:
                rec(event="step", step=step, loss=round(loss, 5), ema=round(ema, 5), lr=lr_at(step - 1), gnorm=round(gn, 4), sup=sup, micro=len(group), s=round(time.time() - t0, 3),
                    tok_s=round(seen / (time.time() - t_start)))
            if drows and cfg["dev_every"] and step % cfg["dev_every"] == 0 and step < total:
                rec(event="dev", step=step, loss=round(dev_loss(eng, drows, cfg["micro_tokens"], dev), 5))
    res = dict(event="done", steps=step, seconds=round(time.time() - t_start, 1), padded_tokens=seen, supervised_tokens=sup_seen, tok_s=round(seen / max(1e-9, time.time() - t_start)), final_ema=ema)
    if drows: res["dev_loss"] = round(dev_loss(eng, drows, cfg["micro_tokens"], dev), 5)
    rec(**res); eng.zero_grads(); del opt; torch.cuda.empty_cache()
    return eng, res


if __name__ == "__main__":
    for k in ("EPODE_MOE_GROUPED", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_FAST_GEN"): os.environ.setdefault(k, "0")
    sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from flag_eval_build import build
    cfg = json.load(open(sys.argv[1])); m = build(cfg["base"], "/opt/flag_eval/full_C.json"); m.train()
    eng, res = train(cfg, m); print(json.dumps(res))
    torch.save(eng.delta_state(), os.path.join(cfg["out"], "delta.pt")); print("saved", os.path.join(cfg["out"], "delta.pt"))
