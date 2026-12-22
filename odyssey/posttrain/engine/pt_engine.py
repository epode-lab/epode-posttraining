#!/usr/bin/env python3
"""pt_engine.py (Odyssey 15B post-training, H100 NVL 94 GB, 2026-12-22): training step for a chosen subset of the parameters.

Built on fast_train4.py (hand-written forward + backward, fused element-wise kernels, load-sorted expert tiers). Differences:
  * `train` names the parameter groups that learn; every other weight is frozen: no gradient GEMM, no .grad, no optimizer state.
      attn    attention projections, q/k norms, value-residual mixers      norm    block norms and the final norm
      shared  shared expert of every routed layer                           dense   the dense feed-forward layers
      emb     token embedding (tied to the output head)                     router  routing matrices
      experts routed experts (13.6B of the 15.1B parameters; frozen by default so that everything fits one 94 GB card)
    expert_k = K: besides the groups, the K busiest routed experts of every layer learn (K = 8 of 80: 1.36B parameters, about 16 GB of
    gradient and optimizer state). All 80 need about 180 GB with this optimizer, which no single card here has.
    The gradient still flows through frozen layers to the layers below them.
  * step(tokens, weights, denom): supervised fine-tuning loss = sum(weights * nll) / denom. weights (B, T-1) is 1 on the reply tokens
    that are trained and 0 elsewhere (prompt, padding). Rows are right-padded; under causal attention padding cannot reach real tokens.
    denom = number of supervised tokens of the whole optimizer step (so micro-batches add up to a per-token mean).
  * delta_state() / load_delta(): only the trained tensors are saved (about 3 GB for the default groups instead of 30 GB).
"""
import os, torch, torch.nn.functional as F
import fast_train4 as F4
from fast_train4 import (BF, _norm0, _add_norm, _add2_norm, _add_normroute, _norm_bwd0, _norm_bwd_add, _norm_bwd_add3, _gate_bwd, _qg_bwd, _kv_bwd,
                         _kv_bwd0, _swiglu, _swiglu_bwd, _gout_dot, _pairsum, _route_bwd, _ce_grad)

GROUPS = ("attn", "norm", "shared", "dense", "emb", "router", "experts")


def group_of(n):
    if n == "emb.weight" or n == "head.weight": return "emb"
    if ".attn." in n: return "attn"
    if n.endswith(("n1.weight", "n2.weight")) or n == "norm.weight": return "norm"
    if n.endswith("ffn.router"): return "router"
    if ".ffn.shared." in n: return "shared"
    if n.endswith(("ffn.w13", "ffn.w2")): return "experts"
    if n.endswith(("ffn.w13.weight", "ffn.w2.weight")): return "dense"
    raise ValueError(f"no parameter group for {n}")


def group_name(n):
    """group_of for optimizer names: an expert slice ("<name>::slice") belongs to "experts"."""
    return "experts" if n.endswith("::slice") else group_of(n)


def lr_mult_exact(named, by_group):
    """{parameter name: multiplier} from {"experts": 0.5, "router": 0.1, ...} for CompactAdamW(lr_exact=...)."""
    return {n: float(by_group[group_name(n)]) for n, _ in named if group_name(n) in (by_group or {})}


class SliceParam:
    """The first k experts of a routed layer's weight tensor (E, a, b), presented to the optimizer as a tensor of its own (gradient sum,
    master copy and moments only for those k experts)."""

    def __init__(s, p, k):
        s.p, s.k, s.grad, s.dtype = p, k, None, p.dtype

    @property
    def data(s): return s.p.data[:s.k]

    @data.setter
    def data(s, v): s.p.data[:s.k].copy_(v)

    @property
    def shape(s): return s.p.data[:s.k].shape

    def detach(s): return s.p.data[:s.k]

    def dim(s): return s.p.dim()

    def numel(s): return s.p.data[:s.k].numel()


class PTEngine(F4.FastTrain4):
    def __init__(s, model, train=("attn", "norm", "shared", "dense", "emb"), loss_chunk=8192, expert_k=0):
        super().__init__(model, loss_chunk)
        s.train = set(train); assert s.train <= set(GROUPS)
        s.named = [(n, p) for n, p in model.named_parameters() if group_of(n) in s.train]
        for n, p in model.named_parameters(): p.requires_grad_(False)
        # expert_k > 0: the expert_k busiest routed experts of every layer learn too. reorder_experts() has put them in the first rows
        # (physical order = load order), so they are one contiguous slice per weight tensor.
        s.expert_k = 0 if "experts" in s.train else int(expert_k or 0); s.eslice = {}
        if s.expert_k:
            names = {id(p): n for n, p in model.named_parameters()}
            for b in s.moe:
                for nm in ("w13", "w2"):
                    sp = SliceParam(getattr(b.ffn, nm), s.expert_k); s.eslice[(id(b.ffn), nm)] = sp; s.named.append((names[id(getattr(b.ffn, nm))] + "::slice", sp))
        s.n_train = sum(p.numel() for _, p in s.named)

    def ensure_grads(s):
        for _, p in s.named:
            if p.grad is None: p.grad = torch.zeros_like(p.data)

    def zero_grads(s):
        for _, p in s.named: p.grad.zero_()

    def reorder_experts(s, tokens):
        s._counts = []; s.step(tokens); cnt, s._counts = s._counts, None; s.zero_grads()
        import numpy as np
        for i, (blk, c) in enumerate(zip(s.moe, cnt)):
            idx = torch.as_tensor(np.argsort(-c, kind="stable"), device=blk.ffn.w13.device)
            s._permute(blk.ffn, idx); s.perm[i] = idx if s.perm[i] is None else s.perm[i][idx]

    def delta_state(s):
        """The trained tensors (CPU copies). Routed experts and routers, if trained, are written in their original order."""
        out = {}; inv = {id(b.ffn): (torch.argsort(s.perm[i]) if s.perm[i] is not None else None) for i, b in enumerate(s.moe)}
        mods = dict(s.m.named_modules())
        for n, p in s.named:
            t = p.detach()
            if isinstance(p, SliceParam):                                   # trained expert slice: values + the original ids of those experts
                i = next(k for k, b in enumerate(s.moe) if any(getattr(b.ffn, nm) is p.p for nm in ("w13", "w2")))
                out[n] = t.cpu().clone(); out[n[:-7] + "::idx"] = (s.perm[i][:p.k] if s.perm[i] is not None else torch.arange(p.k)).cpu().clone(); continue
            if group_of(n) in ("experts", "router"):
                iv = inv[id(mods[n.rsplit(".", 1)[0]])]
                if iv is not None: t = t.index_select(0, iv)
            out[n] = t.cpu().clone()
        return out

    def load_delta(s, state):
        mods = dict(s.m.named_modules()); pm = dict(s.m.named_parameters())
        for n, t in state.items():
            if n.endswith("::idx"): continue
            if n.endswith("::slice"):                                       # expert slice saved with original expert ids -> their physical rows now
                p = pm[n[:-7]]; i = next(k for k, b in enumerate(s.moe) if any(getattr(b.ffn, nm) is p for nm in ("w13", "w2")))
                idx = state[n[:-7] + "::idx"].to(p.device)
                phys = idx if s.perm[i] is None else torch.argsort(s.perm[i])[idx]
                p.data[phys] = t.to(p.device, p.dtype); continue
            p = pm[n]; t = t.to(p.device, p.dtype)
            if group_of(n) in ("experts", "router"):
                i = next(k for k, b in enumerate(s.moe) if b.ffn is mods[n.rsplit(".", 1)[0]])
                if s.perm[i] is not None: t = t.index_select(0, s.perm[i])
            p.data.copy_(t)

    # ---- backward pieces with frozen groups
    def _attn_bwd(s, blk, g16, h, ent, v1, gv1):
        if "attn" in s.train: return super()._attn_bwd(blk, g16, h, ent, v1, gv1)
        a, c = blk.attn, s.c
        B, T, d = g16.shape; N = B * T; H, K, D = c.n_head, c.n_kv, c.head_dim
        cos, sin = ent["tab"]; qg, kv, y = ent["qg"], ent["kv"], ent["y"]; ent.pop("z")
        gy, gg = _gate_bwd((g16.reshape(N, d) @ a.wo.weight).reshape(B, T, H * D), y.detach(), qg[..., H * D:])
        gq, gkx, gvx = torch.autograd.grad(y, (ent["q"], ent["kx"], ent["vx"]), gy)
        gqg, _ = _qg_bwd(gq, qg[..., :H * D].reshape(B, T, H, D), ent["rq"], a.qn.weight, cos, sin, gg)
        kin = kv[..., :K * D].reshape(B, T, K, D)
        if v1 is None: gkv, _ = _kv_bwd0(gkx, gvx, kin, ent["rk"], a.kn.weight, cos, sin, gv1, K)
        else:
            gkv, _, g1, _ = _kv_bwd(gkx, gvx, kin, ent["rk"], a.kn.weight, cos, sin, kv[..., K * D:].reshape(B, T, K, D), v1, a.lam, K); gv1.add_(g1)
        return torch.addmm(gqg.reshape(N, -1) @ a.wqg.weight, gkv.reshape(N, -1), a.wkv.weight).reshape(B, T, d)

    @staticmethod
    def _mlp_bwd_t(mlp, g2d, h2d, ab, train):
        if train: mlp.w2.weight.grad.addmm_(g2d.t(), _swiglu(ab))
        gab = _swiglu_bwd(g2d @ mlp.w2.weight, ab)
        if train: mlp.w13.weight.grad.addmm_(gab.t(), h2d)
        return gab @ mlp.w13.weight

    def _experts_bwd(s, f, gy, h, w, ent):
        if "experts" in s.train: return super()._experts_bwd(f, gy, h, w, ent)
        ab, outp, s0, s1, src = ent["ab"], ent["outp"], ent["s0"], ent["s1"], ent["src"]
        N, d = h.shape; rows, f2 = ab.shape; k = s.expert_k
        wsel = torch.zeros(rows, device=h.device); wsel[s0] = w[:, 0]; wsel[s1] = w[:, 1]
        gout, dot = _gout_dot(gy, src, wsel, outp)
        gxp = torch.empty(rows, d, device=h.device, dtype=h.dtype)
        if k:
            G13, G2 = s.eslice[(id(f), "w13")].grad, s.eslice[(id(f), "w2")].grad; xp = h.index_select(0, src)
        for base, L, cap, a in ent["tiers"]:
            sl = slice(base, base + L * cap); n = max(0, min(a + L, k) - a)                 # n experts of this tier are trained
            if L == 1:
                gab = _swiglu_bwd(gout[sl] @ f.w2[a], ab[sl])
                if n: G2[a].addmm_(gout[sl].t(), _swiglu(ab[sl])); G13[a].addmm_(gab.t(), xp[sl])
                torch.mm(gab, f.w13[a], out=gxp[sl])
            else:
                abt = ab[sl].view(L, cap, f2); go = gout[sl].view(L, cap, d)
                gab = _swiglu_bwd(torch.bmm(go, f.w2[a:a + L]), abt)
                if n:
                    G2[a:a + n].baddbmm_(go[:n].transpose(1, 2), _swiglu(abt[:n])); G13[a:a + n].baddbmm_(gab[:n].transpose(1, 2), xp[sl].view(L, cap, d)[:n])
                torch.bmm(gab, f.w13[a:a + L], out=gxp[sl].view(L, cap, d))
        return _pairsum(gxp, s0, s1), torch.stack([dot[s0], dot[s1]], 1)

    # ---- one training step
    @torch.no_grad()
    def step(s, tokens, weights=None, denom=None, backward=True):
        """Forward + backward on tokens (B, T). weights None: mean next-token loss over all B*(T-1) targets. Otherwise the loss is
        sum(weights * nll) / denom (denom defaults to the number of non-zero weights). Gradients are added to .grad of the trained
        groups. Returns (loss contribution, number of supervised tokens). backward=False: loss only."""
        m, c = s.m, s.c; B, T = tokens.shape; N = B * T; d = c.d; dev = tokens.device; Kt = c.moe_top_k; tr = s.train
        s.ensure_grads()
        tl, tg = s._rope_tab(T, c.rope_theta, dev), s._rope_tab(T, c.rope_theta_global or c.rope_theta, dev)
        blocks = list(m.blocks); tape = []
        x = m.emb(tokens).float() * (d ** .5)
        h, r = _norm0(x, blocks[0].n1.weight)
        v1 = None
        for li, blk in enumerate(blocks):
            ent = dict(h1=h, r1=r)
            a, v = s._attn_fwd(blk, h, tg if blk.is_global else tl, v1, ent)
            if v1 is None: v1 = v
            wn = blocks[li + 1].n1.weight if li + 1 < len(blocks) else m.norm.weight
            if blk.is_moe:
                f = blk.ffn
                x, h2, r2, logits = _add_normroute(x, a, blk.n2.weight, f.router)
                hN = h2.reshape(N, d)
                sc = torch.sigmoid(logits.reshape(N, -1))
                idx = torch.topk(sc + f.bias, Kt, dim=-1).indices
                sk = sc.gather(-1, idx); ssum = sk.sum(-1, keepdim=True); w = sk / ssum
                ye = s._experts_fwd(f, hN, w, idx, ent)
                ys = s._mlp_fwd(f.shared, hN, ent, "abs")
                ent.update(h2=h2, r2=r2, sk=sk, ssum=ssum, w=w, idx=idx)
                x, h, r = _add2_norm(x, ye.reshape(B, T, d), ys.reshape(B, T, d), wn)
            else:
                x, h2, r2 = _add_norm(x, a, blk.n2.weight)
                ym = s._mlp_fwd(blk.ffn, h2.reshape(N, d), ent, "abs")
                ent.update(h2=h2, r2=r2)
                x, h, r = _add_norm(x, ym.reshape(B, T, d), wn)
            tape.append(ent)
        del x
        Wh = m.head.weight
        pos = torch.arange(N, device=dev).view(B, T)[:, :-1].reshape(-1); tgt = tokens[:, 1:].reshape(-1)
        if weights is None:
            nsup = pos.numel(); wt = torch.full((nsup,), 1.0 / (denom or nsup), device=dev)
        else:
            wt = weights.reshape(-1).float(); keep = wt.nonzero().squeeze(1); nsup = keep.numel()
            pos, tgt, wt = pos[keep], tgt[keep], wt[keep] / (denom or max(1, nsup))
        hd = h.reshape(N, d).index_select(0, pos); n = pos.numel()
        gflat = torch.empty(n, d, device=dev, dtype=BF)
        acc = torch.zeros(Wh.shape, device=dev) if "emb" in tr else None
        total = torch.zeros((), device=dev)
        for o in range(0, n, s.loss_chunk):
            hc = hd[o:o + s.loss_chunk]
            nll, gz = _ce_grad(F.linear(hc, Wh), tgt[o:o + s.loss_chunk], wt[o:o + s.loss_chunk], float(c.softcap))
            total += (nll * wt[o:o + s.loss_chunk]).sum()
            if s.keep_nll is not None: s.keep_nll.append(nll)
            if not backward: continue
            if acc is not None: acc += torch.mm(gz.t(), hc)
            gflat[o:o + s.loss_chunk] = gz @ Wh
        if not backward:                                   # forward only (dev loss): drop the tape, touch no gradient
            tape.clear(); return float(total), nsup
        gh = torch.zeros(N, d, device=dev, dtype=BF).index_copy_(0, pos, gflat).view(B, T, d); del gflat, hd
        gx, g16, gw = _norm_bwd0(gh, h, r, m.norm.weight); del gh, h, r
        if "norm" in tr: m.norm.weight.grad.add_(gw)
        gv1 = torch.zeros(B, T, c.n_kv, c.head_dim, device=dev)
        for li in range(len(blocks) - 1, -1, -1):
            blk = blocks[li]; ent = tape.pop(); h2 = ent["h2"]; hN = h2.reshape(N, d)
            if blk.is_moe:
                f = blk.ffn
                ga = s._mlp_bwd_t(f.shared, g16.reshape(N, d), hN, ent["abs"], "shared" in tr)
                gb, gwk = s._experts_bwd(f, gx.reshape(N, d), hN, ent["w"], ent)
                gl = torch.zeros(N, f.router.size(0), device=dev).scatter_(1, ent["idx"], _route_bwd(gwk, ent["w"], ent["sk"], ent["ssum"]))
                if "router" in tr: f.router.grad.addmm_(gl.t(), hN.float())
                gx, g16, gw = _norm_bwd_add3(gx, ga.reshape(B, T, d), gb.reshape(B, T, d), (gl @ f.router).reshape(B, T, d), h2, ent["r2"], blk.n2.weight)
            else:
                ga = s._mlp_bwd_t(blk.ffn, g16.reshape(N, d), hN, ent["abs"], "dense" in tr)
                gx, g16, gw = _norm_bwd_add(gx, ga.reshape(B, T, d), h2, ent["r2"], blk.n2.weight)
            if "norm" in tr: blk.n2.weight.grad.add_(gw)
            gh1 = s._attn_bwd(blk, g16, ent["h1"], ent, None if li == 0 else v1, gv1)
            gx, g16, gw = _norm_bwd_add(gx, gh1, ent["h1"], ent["r1"], blk.n1.weight)
            if "norm" in tr: blk.n1.weight.grad.add_(gw)
            del ent
        if acc is not None:
            acc.index_add_(0, tokens.reshape(-1), gx.reshape(N, d) * (d ** .5)); Wh.grad.add_(acc)
        return float(total), nsup
