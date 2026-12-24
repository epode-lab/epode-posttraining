#!/usr/bin/env python3
"""pt_opt.py (Odyssey post-training, 2026-12-22; from fast_opt.py): AdamW with all state on the GPU, for all or a named subset of the parameters.

Per bf16 weight tensor: fp32 master copy + first and second moment (bf16 by default: 4 + 2 + 2 bytes per parameter next to the 2-byte
working weight and the 2-byte gradient sum = 181 GB for 15.12B parameters). fp32 parameters (norm weights, routers, value-residual
mixers) are their own master. One fused kernel per tensor reads gradient, moments and master and writes moments, master and the new
bf16 working weight (FT_COMPILE=1), then the gradient sum is zeroed.
bf16 moments are safe for beta2 <= 0.97 (the decay step is far above bf16 resolution); use moment_dtype=torch.float32 for beta2 near 1.
"""
import os, math, torch

COMPILE = os.environ.get("FT_COMPILE", "0") == "1"


def _cd(fn):
    return torch.compile(fn, dynamic=True) if COMPILE else fn


@_cd
def _adamw(g, m, v, w, gs: float, b1: float, b2: float, step: float, c2: float, eps: float, decay: float):
    gf = g.float() * gs
    mf = m.float() * b1 + gf * (1 - b1)
    vf = v.float() * b2 + gf * gf * (1 - b2)
    w = w * decay - step * mf / (vf.sqrt() / c2 + eps)
    return mf.to(m.dtype), vf.to(v.dtype), w, w.to(g.dtype)


@_cd
def _sumsq(g):
    return g.float().pow(2).sum()


class NonFiniteGradient(FloatingPointError):
    """The gradient norm is NaN or infinite; the optimizer made no update (weights, moments, master copies and step count unchanged)."""


class CompactAdamW:
    def __init__(s, model, lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, moment_dtype=torch.bfloat16, lr_mult=None, no_decay=("emb", "norm", "n1", "n2", "qn", "kn", "lam", "router"), named=None, lr_exact=None):
        s.lr, s.b1, s.b2, s.eps, s.wd, s.t = lr, betas[0], betas[1], eps, weight_decay, 0
        assert moment_dtype == torch.float32 or s.b2 <= 0.97, "bf16 second moment needs beta2 <= 0.97"
        s.names, s.ps = zip(*(named if named is not None else [(n, p) for n, p in model.named_parameters()]))      # named: only these parameters are trained
        s.master = [p.data if p.dtype == torch.float32 else p.detach().float() for p in s.ps]
        s.m = [torch.zeros_like(p.detach(), dtype=moment_dtype) for p in s.ps]          # p may be a SliceParam (first k experts of a tensor)
        s.v = [torch.zeros_like(p.detach(), dtype=moment_dtype) for p in s.ps]
        s.mult = [(lr_exact or {}).get(n, next((v for k, v in (lr_mult or {}).items() if k in n), 1.0)) for n in s.names]     # lr_exact: by full name (e.g. per group, pt_engine.lr_mult_exact)
        s.decay = [not any(k in n.split(".") or n.startswith(k) for k in no_decay) and p.dim() >= 2 for n, p in zip(s.names, s.ps)]

    @torch.no_grad()
    def grad_norm(s, scale=1.0):
        return float(torch.stack([_sumsq(p.grad.reshape(-1)) for p in s.ps]).sum().sqrt()) * scale

    @torch.no_grad()
    def step(s, lr=None, grad_scale=1.0, clip=None, check_finite=True):
        """One AdamW update from the gradient sums in .grad (multiplied by grad_scale, e.g. 1 / micro-batches), then zero them.
        clip: maximum global gradient norm (after grad_scale). Returns the gradient norm when clip is given (or check_finite is on).
        check_finite: before anything is changed, raise NonFiniteGradient if the gradient norm is NaN or infinite."""
        lr = s.lr if lr is None else lr; gn = None
        if clip is not None or check_finite:
            gn = s.grad_norm(grad_scale)
            if not math.isfinite(gn):
                raise NonFiniteGradient(f"gradient norm is {gn}; no update was made")
            if clip is not None and gn > clip: grad_scale *= clip / gn
        s.t += 1
        c1, c2 = 1 - s.b1 ** s.t, math.sqrt(1 - s.b2 ** s.t)
        for i, p in enumerate(s.ps):
            l = lr * s.mult[i]
            m, v, w, w16 = _adamw(p.grad.reshape(-1), s.m[i].reshape(-1), s.v[i].reshape(-1), s.master[i].reshape(-1), float(grad_scale), s.b1, s.b2,
                                  l / c1, c2, s.eps, 1.0 - (l * s.wd if s.decay[i] else 0.0))
            s.m[i], s.v[i], s.master[i] = m.view(p.shape), v.view(p.shape), w.view(p.shape)
            p.data = w16.view(p.shape)
            if p.dtype == torch.float32: s.master[i] = p.data
            p.grad.zero_()
        return gn

    def permute_rows(s, param, idx):
        """Apply the same row permutation to the optimizer state of `param` (after FastTrain4 reordered a layer's experts)."""
        i = next(k for k, p in enumerate(s.ps) if p is param)
        for st in (s.m, s.v, s.master):
            if st[i] is not param.data: st[i] = st[i].index_select(0, idx)
        if param.dtype == torch.float32: s.master[i] = param.data
