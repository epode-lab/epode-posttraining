#!/usr/bin/env python3
"""fast_train4.py (MI350X pod, 2026-12-22): Odyssey 15B training step with a fully hand-written backward pass (no autograd graph).

Same parameters, maths and dtypes as the evaluation port (bf16 GEMMs, fp32 residual stream, fp32 RMSNorm / RoPE / router, value residual,
sigmoid output gate, top-k routed experts + shared expert, tied head with tanh soft cap).
  * every weight gradient is a GEMM that adds straight into .grad (addmm_ / baddbmm_), nothing is copied or re-added
  * routed experts: tiers of neighbouring experts share one batched GEMM on views of the weights (no gather). reorder_experts() sorts
    every layer's experts by load once (weights, router rows and bias move together, the function of the model is unchanged);
    restore_order() puts them back before a checkpoint is written
  * the fp32 residual stream is never stored: norms keep their bf16 output and one scale per row
  * element-wise chains are single fused kernels (FT_COMPILE=1, torch.compile with dynamic shapes)
  * attention: flash SDPA; its backward is the only place autograd is used (three leaves per layer)
.grad must be zeroed, not set to None, between optimizer steps (step() creates missing .grad tensors).
Use: ft = FastTrain4(model); ft.reorder_experts(calibration_tokens); loss = ft.step(tokens[, weights]); ...; ft.restore_order()
"""
import os, numpy as np, torch, torch.nn.functional as F

EPS = torch.finfo(torch.float32).eps
BF = torch.bfloat16
COMPILE = os.environ.get("FT_COMPILE", "0") == "1"
LAM = float(os.environ.get("FT_LAM", "4000"))            # price of one expert tier, in padded rows
SUB = int(os.environ.get("FT_SUB", "4"))                 # local attention beyond one window: sub-blocks of window / SUB queries
STAT, NTIER = [], []                                     # padded rows / real rows and tiers of every routed layer call (debug)


def _cd(fn):
    return torch.compile(fn, dynamic=True) if COMPILE else fn


# ------------------------------------------------------------------ fused element-wise functions
def _rms(x):
    return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


@_cd
def _norm0(x, w):
    r = _rms(x)
    return (x * r * w).to(BF), r


@_cd
def _add_norm(x, a, w):
    x = x + a
    r = _rms(x)
    return x, (x * r * w).to(BF), r


@_cd
def _add2_norm(x, a, b, w):
    x = x + a + b
    r = _rms(x)
    return x, (x * r * w).to(BF), r


@_cd
def _add_normroute(x, a, w, router):
    x = x + a
    r = _rms(x)
    h32 = x * r * w
    return x, h32.to(BF), r, F.linear(h32, router)


def _nb(gf, h, r, w):                                    # backward of h = (x * r * w) from the stored output: (dL/dx, dL/dw)
    hf = h.float(); t = gf * hf
    return r * (gf * w - (hf / w) * t.mean(-1, keepdim=True)), t.sum(dim=(0, 1)) / w


@_cd
def _norm_bwd0(g, h, r, w):
    gx, gw = _nb(g.float(), h, r, w)
    return gx, gx.to(BF), gw


@_cd
def _norm_bwd_add(gx, g, h, r, w):
    d, gw = _nb(g.float(), h, r, w)
    gx = gx + d
    return gx, gx.to(BF), gw


@_cd
def _norm_bwd_add3(gx, g1, g2, g3, h, r, w):
    d, gw = _nb(g1.float() + g2.float() + g3, h, r, w)
    gx = gx + d
    return gx, gx.to(BF), gw


@_cd
def _qk_fwd(q, w, cos, sin):                             # q (B, T, H, D) bf16 -> RMSNorm + RoPE, (B, H, T, D) bf16
    qf = q.float()
    r = _rms(qf)
    x1, x2 = (qf * r * w).chunk(2, -1)
    y = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return y.to(BF).transpose(1, 2).contiguous(), r


def _qkb(gf, q, r, w, cos, sin):                         # gf (B, T, H, D) fp32 gradient of the RoPE output
    g1, g2 = gf.chunk(2, -1)
    gn = torch.cat([g1 * cos + g2 * sin, g2 * cos - g1 * sin], -1)
    qf = q.float(); gp = gn * w
    s = (gp * qf).sum(-1, keepdim=True)
    return r * gp - qf * (r.pow(3) * (s / q.size(-1))), (gn * qf * r).sum(dim=(0, 1, 2))


@_cd
def _lerp_fwd(v, v1, lam):
    vf = v.float()
    return (vf + lam * (v1.float() - vf)).to(BF)


@_cd
def _gate_fwd(y, g):                                     # y (B, H, T, D), g (B, T, H*D) -> (B, T, H*D)
    B, H, T, D = y.shape
    return y.transpose(1, 2).reshape(B, T, H * D) * torch.sigmoid(g)


@_cd
def _gate_bwd(gz, y, g):
    B, H, T, D = y.shape
    sig = torch.sigmoid(g)
    return (gz * sig).reshape(B, T, H, D).transpose(1, 2).contiguous(), gz * y.transpose(1, 2).reshape(B, T, H * D) * (sig * (1 - sig))


@_cd
def _qg_bwd(gq, q, r, w, cos, sin, gg):                  # gq (B, H, T, D) from attention, gg (B, T, H*D) gate half -> d(qg) (B, T, 2*H*D)
    B, H, T, D = gq.shape
    gpre, gw = _qkb(gq.transpose(1, 2).float(), q, r, w, cos, sin)
    return torch.cat([gpre.to(BF).reshape(B, T, H * D), gg], -1), gw


@_cd
def _kv_bwd(gkx, gvx, k, r, w, cos, sin, v, v1, lam, K: int):
    """gkx, gvx (B, H, T, D) from attention (H = K * G, or H = K when the layer kept its KV heads) -> d(kv) (B, T, 2*K*D), d(kn),
    fp32 d(v1) part, d(lam)."""
    B, H, T, D = gkx.shape
    gk = gkx.reshape(B, K, H // K, T, D).float().sum(2).transpose(1, 2)               # (B, T, K, D)
    gvm = gvx.reshape(B, K, H // K, T, D).float().sum(2).transpose(1, 2)
    gpre, gw = _qkb(gk, k, r, w, cos, sin)
    gkv = torch.cat([gpre.to(BF).reshape(B, T, K * D), (gvm * (1 - lam)).to(BF).reshape(B, T, K * D)], -1)
    return gkv, gw, gvm * lam, (gvm * (v1.float() - v.float())).sum()


@_cd
def _kv_bwd0(gkx, gvx, k, r, w, cos, sin, gv1, K: int):   # first layer: v is the value residual itself
    B, H, T, D = gkx.shape
    gk = gkx.reshape(B, K, H // K, T, D).float().sum(2).transpose(1, 2)
    gvm = gvx.reshape(B, K, H // K, T, D).float().sum(2).transpose(1, 2) + gv1
    gpre, gw = _qkb(gk, k, r, w, cos, sin)
    return torch.cat([gpre.to(BF).reshape(B, T, K * D), gvm.to(BF).reshape(B, T, K * D)], -1), gw


@_cd
def _swiglu(ab):
    a, b = ab.chunk(2, -1)
    return F.silu(a) * b


@_cd
def _swiglu_bwd(gact, ab):                               # d(silu(a) * b) for ab = cat(a, b)
    a, b = ab.chunk(2, -1)
    sa = torch.sigmoid(a)
    return torch.cat([gact * b * (sa * (1 + a * (1 - sa))), gact * (a * sa)], -1)


@_cd
def _combine2(outp, s0, s1, w0, w1):
    return outp[s0].float() * w0 + outp[s1].float() * w1


@_cd
def _gout_dot(gy, src, wsel, outp):                      # per padded row: weighted gradient of the expert output, and <gy, out>
    g = gy[src]
    return (g * wsel[:, None]).to(BF), (g * outp.float()).sum(-1)


@_cd
def _pairsum(gxp, s0, s1):
    return gxp[s0] + gxp[s1]


@_cd
def _route_bwd(gw, w, sk, ssum):                         # w = sk / sum(sk), sk = sigmoid(logit) of the chosen experts -> d(logit)
    return (gw - (gw * w).sum(-1, keepdim=True)) / ssum * sk * (1 - sk)


@_cd
def _ce_grad(z, tgt, wtok, cap: float):
    """z (n, V) bf16 head output -> (nll (n,), dL/dz bf16) for nll of softcap(z) weighted by wtok (n,) (already divided by the count)."""
    t = torch.tanh(z.float() / cap)
    lsm = torch.log_softmax(t * cap, -1)
    nll = -lsm.gather(1, tgt[:, None])[:, 0]
    p = lsm.exp().scatter_add(1, tgt[:, None], torch.full_like(nll, -1.0)[:, None])
    return nll, (p * (1 - t * t) * wtok[:, None]).to(BF)


def plan_contig(c, lam):
    """c (E,) pairs per expert in physical order -> (tiers [(row0, n_experts, cap, first_expert)], rowbase (E,), rows): neighbouring
    experts first..first+n share one batched GEMM of cap rows each. Minimises padded rows + lam per tier."""
    E = len(c); c = c.astype(np.float64)
    M = np.maximum.accumulate(np.triu(np.tile(c, (E, 1))), axis=1)                # M[j, i] = max(c[j..i]) for i >= j
    best = np.zeros(E + 1); prev = np.zeros(E + 1, dtype=np.int64); ar = np.arange(E, dtype=np.float64)
    for i in range(1, E + 1):
        cost = best[:i] + (i - ar[:i]) * M[:i, i - 1] + lam
        k = int(cost.argmin()); best[i] = cost[k]; prev[i] = k
    cuts = []; i = E
    while i > 0:
        cuts.append((int(prev[i]), i)); i = int(prev[i])
    rowbase = np.zeros(E, dtype=np.int64); tiers = []; base = 0
    for a, b in reversed(cuts):
        cap = int(M[a, b - 1])
        if cap == 0: continue
        rowbase[a:b] = base + np.arange(b - a) * cap
        tiers.append((base, b - a, cap, a)); base += (b - a) * cap
    return tiers, rowbase, base


class FastTrain4:
    def __init__(s, model, loss_chunk=8192):
        s.m, s.c, s.loss_chunk = model, model.config, loss_chunk
        s._tab = {}; s._counts = None; s.keep_nll = None       # keep_nll = [] collects the per-target losses of the next steps (debug)
        for n, p in model.named_parameters():
            if p.dim() == 1 and (n.endswith("n1.weight") or n.endswith("n2.weight") or n == "norm.weight"):
                assert float(p.detach().abs().min()) > 1e-3, f"{n}: a norm weight is close to zero, the stored-output norm backward needs the exact form"
        s.moe = [b for b in model.blocks if b.is_moe]
        s.perm = [None] * len(s.moe)                      # physical position -> original expert, per routed layer

    # ---- expert order
    def ensure_grads(s):
        for p in s.m.parameters():
            if p.grad is None: p.grad = torch.zeros_like(p)

    @staticmethod
    def _permute(f, idx):
        for t in (f.w13, f.w2, f.router, f.bias):
            t.data.copy_(t.data.index_select(0, idx))
            if getattr(t, "grad", None) is not None: t.grad.copy_(t.grad.index_select(0, idx))

    def reorder_experts(s, tokens):
        """Sort every routed layer's experts by their load on `tokens` (busiest first). Call before optimizer state exists, or permute it too."""
        s._counts = []; s.step(tokens); cnt, s._counts = s._counts, None
        for p in s.m.parameters(): p.grad.zero_()
        for i, (blk, c) in enumerate(zip(s.moe, cnt)):
            idx = torch.as_tensor(np.argsort(-c, kind="stable"), device=blk.ffn.w13.device)
            s._permute(blk.ffn, idx)
            s.perm[i] = idx if s.perm[i] is None else s.perm[i][idx]

    def restore_order(s):
        for i, blk in enumerate(s.moe):
            if s.perm[i] is not None:
                s._permute(blk.ffn, torch.argsort(s.perm[i])); s.perm[i] = None

    # ---- tables
    def _rope_tab(s, T, theta, dev):
        key = (T, theta)
        if key not in s._tab:
            c = s.c
            inv = 1.0 / (theta ** (torch.arange(0, c.head_dim, 2, device=dev).float() / c.head_dim))
            f = torch.arange(T, device=dev).float()[:, None] * inv
            s._tab[key] = (f.cos()[None, :, None], f.sin()[None, :, None])
        return s._tab[key]

    def _band(s, Wb, W, G, dev):
        if ("band", Wb, W, G) not in s._tab:             # query ii of a sub-block, key jj of its W + Wb keys: visible iff ii < jj <= ii + W
            i = torch.arange(Wb, device=dev)[:, None]; j = torch.arange(W + Wb, device=dev)[None, :]
            s._tab[("band", Wb, W, G)] = ((j > i) & (j <= i + W)).repeat(G, 1)      # the G query heads of a KV head lie along the query axis
        return s._tab[("band", Wb, W, G)]

    def _sdpa_window(s, q, k, v):
        """Sliding-window attention for T > window. q (B, H, T, D); k, v (B, K, T, D) with K KV heads (query head h reads KV head h // G).
        The first window of queries is plain causal. The rest runs in sub-blocks of window / SUB queries over their own window + sub-block
        keys under a band mask, with the G query heads of each KV head folded into the query axis: keys and values are never copied G
        times, the masked rectangle is (1 + 1/SUB) x the useful work and no T x T matrix exists."""
        W = s.c.window; B, H, T, D = q.shape; K = k.size(1); G = H // K
        Wb = W // SUB
        assert T % Wb == 0 and W % SUB == 0, "sequence length must be a multiple of window / FT_SUB"
        n = (T - W) // Wb
        y0 = F.scaled_dot_product_attention(q[:, :, :W], k[:, :, None, :W].expand(B, K, G, W, D).reshape(B, H, W, D),
                                            v[:, :, None, :W].expand(B, K, G, W, D).reshape(B, H, W, D), is_causal=True)
        qc = q[:, :, W:].reshape(B, K, G, n, Wb, D).permute(0, 3, 1, 2, 4, 5).reshape(B * n, K, G * Wb, D)
        kc = k.unfold(2, W + Wb, Wb).permute(0, 2, 1, 4, 3).reshape(B * n, K, W + Wb, D)   # keys [j*Wb, j*Wb + W + Wb) for sub-block j
        vc = v.unfold(2, W + Wb, Wb).permute(0, 2, 1, 4, 3).reshape(B * n, K, W + Wb, D)
        yc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=s._band(Wb, W, G, q.device))
        return torch.cat([y0, yc.reshape(B, n, K, G, Wb, D).permute(0, 2, 3, 1, 4, 5).reshape(B, H, n * Wb, D)], 2)

    # ---- attention
    def _attn_fwd(s, blk, h, tab, v1, ent):
        a, c = blk.attn, s.c
        B, T = h.shape[:2]; H, K, D = c.n_head, c.n_kv, c.head_dim; G = H // K
        cos, sin = tab
        qg = F.linear(h, a.wqg.weight); kv = F.linear(h, a.wkv.weight)
        q, rq = _qk_fwd(qg[..., :H * D].reshape(B, T, H, D), a.qn.weight, cos, sin)
        k, rk = _qk_fwd(kv[..., :K * D].reshape(B, T, K, D), a.kn.weight, cos, sin)
        v = kv[..., K * D:].reshape(B, T, K, D)
        vm = v if v1 is None else _lerp_fwd(v, v1, a.lam)
        if blk.is_global or T <= c.window:                                                    # plain causal: flash kernel, KV heads expanded
            kx = k[:, :, None].expand(B, K, G, T, D).reshape(B, H, T, D)                      # query head h reads KV head h // G
            vx = vm.transpose(1, 2)[:, :, None].expand(B, K, G, T, D).reshape(B, H, T, D)
        else:
            kx, vx = k, vm.transpose(1, 2).contiguous()                                      # (B, K, T, D)
        q.requires_grad_(True); kx.requires_grad_(True); vx.requires_grad_(True)
        with torch.enable_grad():
            y = F.scaled_dot_product_attention(q, kx, vx, is_causal=True) if kx.size(1) == H else s._sdpa_window(q, kx, vx)
        z = _gate_fwd(y.detach(), qg[..., H * D:])
        ent.update(qg=qg, kv=kv, rq=rq, rk=rk, q=q, kx=kx, vx=vx, y=y, z=z, tab=tab)
        return F.linear(z, a.wo.weight), v

    def _attn_bwd(s, blk, g16, h, ent, v1, gv1):
        """g16 (B, T, d) bf16 gradient of the attention output -> gradient of its bf16 input h. Adds every weight gradient to .grad;
        adds this layer's share of the value-residual gradient to gv1 (first layer: consumes it)."""
        a, c = blk.attn, s.c
        B, T, d = g16.shape; N = B * T; H, K, D = c.n_head, c.n_kv, c.head_dim
        cos, sin = ent["tab"]; qg, kv, y = ent["qg"], ent["kv"], ent["y"]
        gate = qg[..., H * D:]
        g2 = g16.reshape(N, d)
        a.wo.weight.grad.addmm_(g2.t(), ent.pop("z").reshape(N, H * D))
        gy, gg = _gate_bwd((g2 @ a.wo.weight).reshape(B, T, H * D), y.detach(), gate)
        gq, gkx, gvx = torch.autograd.grad(y, (ent["q"], ent["kx"], ent["vx"]), gy)
        gqg, gqn = _qg_bwd(gq, qg[..., :H * D].reshape(B, T, H, D), ent["rq"], a.qn.weight, cos, sin, gg)
        kin = kv[..., :K * D].reshape(B, T, K, D)
        if v1 is None:
            gkv, gkn = _kv_bwd0(gkx, gvx, kin, ent["rk"], a.kn.weight, cos, sin, gv1, K)
        else:
            gkv, gkn, g1, gl = _kv_bwd(gkx, gvx, kin, ent["rk"], a.kn.weight, cos, sin, kv[..., K * D:].reshape(B, T, K, D), v1, a.lam, K)
            gv1.add_(g1); a.lam.grad.add_(gl.reshape(a.lam.shape))
        a.qn.weight.grad.add_(gqn); a.kn.weight.grad.add_(gkn)
        gqg = gqg.reshape(N, -1); gkv = gkv.reshape(N, -1); h2 = h.reshape(N, d)
        a.wqg.weight.grad.addmm_(gqg.t(), h2); a.wkv.weight.grad.addmm_(gkv.t(), h2)
        return torch.addmm(gqg @ a.wqg.weight, gkv, a.wkv.weight).reshape(B, T, d)

    # ---- feed-forward
    @staticmethod
    def _mlp_fwd(mlp, h2d, ent, key):
        ab = F.linear(h2d, mlp.w13.weight); ent[key] = ab
        return F.linear(_swiglu(ab), mlp.w2.weight)

    @staticmethod
    def _mlp_bwd(mlp, g2d, h2d, ab):
        mlp.w2.weight.grad.addmm_(g2d.t(), _swiglu(ab))
        gab = _swiglu_bwd(g2d @ mlp.w2.weight, ab)
        mlp.w13.weight.grad.addmm_(gab.t(), h2d)
        return gab @ mlp.w13.weight

    def _experts_fwd(s, f, h, w, idx, ent):
        N, d = h.shape; E, f2 = f.w13.shape[:2]; P = 2 * N; dev = h.device
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)                    # (token, choice) pairs grouped by expert
        es = flat[order]
        counts = torch.bincount(flat, minlength=E)
        rank = torch.arange(P, device=dev) - (torch.cumsum(counts, 0) - counts)[es]
        cnt = counts.cpu().numpy()                                   # the layer's only host sync
        if s._counts is not None: s._counts.append(cnt)
        tiers, rowbase, rows = plan_contig(cnt, LAM)
        STAT.append(rows / P); NTIER.append(len(tiers))
        slot = torch.empty(P, dtype=torch.long, device=dev); slot[order] = torch.as_tensor(rowbase, device=dev)[es] + rank
        s0, s1 = slot.view(N, 2).unbind(1)                           # padded row of every (token, choice)
        src = torch.zeros(rows, dtype=torch.long, device=dev); tok = torch.arange(N, device=dev)
        src[s0] = tok; src[s1] = tok                                 # token of every padded row (token 0 on padding: finite, unused)
        xp = h.index_select(0, src)
        ab = torch.empty(rows, f2, device=dev, dtype=h.dtype); outp = torch.empty(rows, d, device=dev, dtype=h.dtype)
        for base, L, cap, a in tiers:
            sl = slice(base, base + L * cap)
            if L == 1:
                torch.mm(xp[sl], f.w13[a].t(), out=ab[sl]); torch.mm(_swiglu(ab[sl]), f.w2[a].t(), out=outp[sl])
            else:
                abt = ab[sl].view(L, cap, f2)
                torch.bmm(xp[sl].view(L, cap, d), f.w13[a:a + L].transpose(1, 2), out=abt)
                torch.bmm(_swiglu(abt), f.w2[a:a + L].transpose(1, 2), out=outp[sl].view(L, cap, d))
        ent.update(ab=ab, outp=outp, s0=s0, s1=s1, src=src, tiers=tiers)
        return _combine2(outp, s0, s1, w[:, 0:1], w[:, 1:2])

    def _experts_bwd(s, f, gy, h, w, ent):
        """gy (N, d) fp32 gradient of the routed output -> (bf16 gradient of h, gradient of the mixing weights (N, 2))."""
        ab, outp, s0, s1, src = ent["ab"], ent["outp"], ent["s0"], ent["s1"], ent["src"]
        N, d = h.shape; rows, f2 = ab.shape
        wsel = torch.zeros(rows, device=h.device); wsel[s0] = w[:, 0]; wsel[s1] = w[:, 1]
        gout, dot = _gout_dot(gy, src, wsel, outp)                  # gout is zero on padding rows, so padding adds nothing to any gradient
        xp = h.index_select(0, src)
        gxp = torch.empty(rows, d, device=h.device, dtype=h.dtype)
        G13, G2 = f.w13.grad, f.w2.grad
        for base, L, cap, a in ent["tiers"]:
            sl = slice(base, base + L * cap)
            if L == 1:
                G2[a].addmm_(gout[sl].t(), _swiglu(ab[sl]))
                gab = _swiglu_bwd(gout[sl] @ f.w2[a], ab[sl])
                G13[a].addmm_(gab.t(), xp[sl]); torch.mm(gab, f.w13[a], out=gxp[sl])
            else:
                go = gout[sl].view(L, cap, d); abt = ab[sl].view(L, cap, f2)
                G2[a:a + L].baddbmm_(go.transpose(1, 2), _swiglu(abt))
                gab = _swiglu_bwd(torch.bmm(go, f.w2[a:a + L]), abt)
                G13[a:a + L].baddbmm_(gab.transpose(1, 2), xp[sl].view(L, cap, d))
                torch.bmm(gab, f.w13[a:a + L], out=gxp[sl].view(L, cap, d))
        return _pairsum(gxp, s0, s1), torch.stack([dot[s0], dot[s1]], 1)

    # ---- one training step
    @torch.no_grad()
    def step(s, tokens, weights=None):
        """Forward + backward on tokens (B, T): next-token cross-entropy averaged over the B*(T-1) targets (or weighted by `weights`
        (B, T-1), e.g. advantages x mask; then the loss is sum(w * nll) / B). Gradients are added to .grad. Returns the loss."""
        m, c = s.m, s.c; B, T = tokens.shape; N = B * T; d = c.d; dev = tokens.device; Kt = c.moe_top_k
        assert Kt == 2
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
        # ---- head + loss in token chunks: analytic gradient, nothing of size (tokens x vocab) is kept
        Wh = m.head.weight
        pos = torch.arange(N, device=dev).view(B, T)[:, :-1].reshape(-1)          # flat position of the input of every target
        tgt = tokens[:, 1:].reshape(-1)
        if weights is None:
            wt = torch.full((pos.numel(),), 1.0 / pos.numel(), device=dev)
        else:                                                                      # only targets with a non-zero weight reach the head
            wt = weights.reshape(-1).float() / B
            keep = wt.nonzero().squeeze(1); pos, tgt, wt = pos[keep], tgt[keep], wt[keep]
        hd = h.reshape(N, d).index_select(0, pos); n = pos.numel()
        gflat = torch.empty(n, d, device=dev, dtype=BF)
        acc = torch.zeros(Wh.shape, device=dev)                                   # fp32 sum of the head / embedding gradient
        total = torch.zeros((), device=dev)
        for o in range(0, n, s.loss_chunk):
            hc = hd[o:o + s.loss_chunk]
            nll, gz = _ce_grad(F.linear(hc, Wh), tgt[o:o + s.loss_chunk], wt[o:o + s.loss_chunk], float(c.softcap))
            total += (nll * wt[o:o + s.loss_chunk]).sum()
            if s.keep_nll is not None: s.keep_nll.append(nll)
            acc += torch.mm(gz.t(), hc)
            gflat[o:o + s.loss_chunk] = gz @ Wh
        gh = torch.zeros(N, d, device=dev, dtype=BF).index_copy_(0, pos, gflat).view(B, T, d); del gflat, hd
        # ---- backward
        gx, g16, gw = _norm_bwd0(gh, h, r, m.norm.weight); m.norm.weight.grad.add_(gw); del gh, h, r
        gv1 = torch.zeros(B, T, c.n_kv, c.head_dim, device=dev)
        for li in range(len(blocks) - 1, -1, -1):
            blk = blocks[li]; ent = tape.pop(); h2 = ent["h2"]; hN = h2.reshape(N, d)
            if blk.is_moe:
                f = blk.ffn
                ga = s._mlp_bwd(f.shared, g16.reshape(N, d), hN, ent["abs"])
                gb, gwk = s._experts_bwd(f, gx.reshape(N, d), hN, ent["w"], ent)
                gl = torch.zeros(N, f.router.size(0), device=dev).scatter_(1, ent["idx"], _route_bwd(gwk, ent["w"], ent["sk"], ent["ssum"]))
                f.router.grad.addmm_(gl.t(), hN.float())
                gx, g16, gw = _norm_bwd_add3(gx, ga.reshape(B, T, d), gb.reshape(B, T, d), (gl @ f.router).reshape(B, T, d), h2, ent["r2"], blk.n2.weight)
            else:
                ga = s._mlp_bwd(blk.ffn, g16.reshape(N, d), hN, ent["abs"])
                gx, g16, gw = _norm_bwd_add(gx, ga.reshape(B, T, d), h2, ent["r2"], blk.n2.weight)
            blk.n2.weight.grad.add_(gw)
            gh1 = s._attn_bwd(blk, g16, ent["h1"], ent, None if li == 0 else v1, gv1)
            gx, g16, gw = _norm_bwd_add(gx, gh1, ent["h1"], ent["r1"], blk.n1.weight)
            blk.n1.weight.grad.add_(gw)
            del ent
        acc.index_add_(0, tokens.reshape(-1), gx.reshape(N, d) * (d ** .5))        # embedding rows (tied to the head)
        Wh.grad.add_(acc)
        return float(total)


FastTrain = FastTrain4
