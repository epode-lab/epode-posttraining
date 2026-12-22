#!/usr/bin/env python3
"""pt_lc_engine.py (Odyssey 15B, long-context training on one 94 GB GPU, 2026-12-22): PTEngine for rows far longer than the trained 4,096.

What it adds to pt_engine.PTEngine:
  * layer recomputation. PTEngine keeps every layer's intermediate tensors for the backward pass (about 88 KB per token per layer,
    2.3 GB per 1,000 tokens over the 26 layers), which caps one micro-batch near 16K tokens. Here the forward pass keeps only the fp32
    residual stream at the input of each layer (12 KB per token per layer); the backward pass rebuilds one layer's tensors at a time from
    that checkpoint and frees them again. Cost: one extra forward pass. The checkpoints stay on the GPU while they fit and go to pinned
    host memory otherwise, so the row length is limited by one layer's tensors (about 12 GB at 131,072 tokens), not by the depth.
    recompute="auto" uses the plain tape whenever it fits (short rows are as fast as before).
  * length-aware queries in the global attention layers (logn_base > 1): the query at position p of a row is multiplied, after q-norm and
    RoPE, by max(1, ln(p + 1) / ln(logn_base)). Queries and keys are RMS-normalised, so the logit range is fixed while the number of keys
    grows with the row; the factor keeps the attention as sharp at 32K as it was at 4K. Exactly 1 inside the first logn_base positions.
    The same factor is in the inference code (longctx/patch_logn.py, config.global_logn_base).
  * train group "gattn": only the attention weights of the global layers (the layers that see beyond the 1,024-token window); the
    backward pass then stops at the lowest global layer.
A row is one document from position 0; positions are row positions."""
import math, torch, torch.nn.functional as F
import torch._dynamo
torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)       # long and short rows, 1 or many rows: more shape regimes than the default limit of 8
import fast_train4 as F4
from fast_train4 import (BF, _norm0, _add_norm, _add2_norm, _add_normroute, _norm_bwd0, _norm_bwd_add, _norm_bwd_add3, _gate_fwd, _gate_bwd, _qk_fwd, _qg_bwd,
                         _kv_bwd, _kv_bwd0, _lerp_fwd, _route_bwd, _ce_grad)
from pt_engine import PTEngine, group_of, GROUPS

TAPE_PER_TOKEN = 100e3          # bytes of intermediate tensors per token per layer (measured about 88e3), with margin
HEAD_PER_TOKEN = 60e3           # head, loss and gradient buffers per token


class LCEngine(PTEngine):
    def __init__(s, model, train=("attn", "norm", "shared", "dense", "emb"), loss_chunk=4096, logn_base=0, recompute="auto", ckpt="auto", reserve_gb=10.0, expert_k=0):
        train = set(train); s.gattn = "gattn" in train; train.discard("gattn")
        super().__init__(model, tuple(train), loss_chunk, expert_k=expert_k)
        blocks = list(model.blocks)
        if s.gattn and "attn" not in s.train:
            ga = {id(p) for b in blocks if b.is_global for p in b.attn.parameters()}
            s.named += [(n, p) for n, p in model.named_parameters() if id(p) in ga]
            s.n_train = sum(p.numel() for _, p in s.named)
        s.logn_base = int(logn_base or 0); s.recompute, s.ckpt, s.reserve = recompute, ckpt, reserve_gb * 2**30
        full = (s.train & {"emb", "norm", "attn", "shared", "dense", "router", "experts"}) or s.expert_k
        s.low = 0 if full else min(i for i, b in enumerate(blocks) if b.is_global)        # lowest layer that holds a trained weight
        s._pin = {}; s._tape_grad = True; s.last = {}

    # ---- tables and buffers
    def _logn(s, T, dev):
        key = ("logn", T, s.logn_base)
        if key not in s._tab:
            p = torch.arange(T, device=dev).float()
            s._tab[key] = torch.clamp(torch.log(p + 1.0) * (1.0 / math.log(s.logn_base)), min=1.0)[None, None, :, None]
        return s._tab[key]

    def _attn_tr(s, blk):
        return "attn" in s.train or (s.gattn and blk.is_global)

    def _avail(s):
        if not torch.cuda.is_available(): return 1 << 50                    # CPU tests: no limit
        free, _ = torch.cuda.mem_get_info()
        return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    def _put(s, x, li, on_cpu):
        if not on_cpu: return x                                  # the layer makes a new residual tensor, so this reference is the checkpoint
        n = x.numel(); buf = s._pin.get(li)
        if buf is None or buf.numel() < n: buf = s._pin[li] = torch.empty(n, dtype=torch.float32).pin_memory()
        buf[:n].copy_(x.reshape(-1)); return (buf, tuple(x.shape))

    @staticmethod
    def _get(ck, dev):
        if isinstance(ck, tuple):
            buf, shape = ck; n = 1
            for k in shape: n *= k
            return buf[:n].to(dev, non_blocking=True).view(shape)
        return ck

    # ---- attention with the length-aware query factor
    def _attn_fwd(s, blk, h, tab, v1, ent):
        a, c = blk.attn, s.c
        B, T = h.shape[:2]; H, K, D = c.n_head, c.n_kv, c.head_dim; G = H // K
        cos, sin = tab
        qg = F.linear(h, a.wqg.weight); kv = F.linear(h, a.wkv.weight)
        q, rq = _qk_fwd(qg[..., :H * D].reshape(B, T, H, D), a.qn.weight, cos, sin)
        k, rk = _qk_fwd(kv[..., :K * D].reshape(B, T, K, D), a.kn.weight, cos, sin)
        qs = None
        if blk.is_global and s.logn_base > 1 and T > s.logn_base:
            qs = s._logn(T, h.device); q = (q * qs).to(BF)
        v = kv[..., K * D:].reshape(B, T, K, D)
        vm = v if v1 is None else _lerp_fwd(v, v1, a.lam)
        if blk.is_global or T <= c.window:                                                    # plain causal: flash kernel, KV heads expanded
            kx = k[:, :, None].expand(B, K, G, T, D).reshape(B, H, T, D)
            vx = vm.transpose(1, 2)[:, :, None].expand(B, K, G, T, D).reshape(B, H, T, D)
        else:
            kx, vx = k, vm.transpose(1, 2).contiguous()
        if s._tape_grad:
            q.requires_grad_(True); kx.requires_grad_(True); vx.requires_grad_(True)
            with torch.enable_grad():
                y = F.scaled_dot_product_attention(q, kx, vx, is_causal=True) if kx.size(1) == H else s._sdpa_window(q, kx, vx)
        else:
            y = F.scaled_dot_product_attention(q, kx, vx, is_causal=True) if kx.size(1) == H else s._sdpa_window(q, kx, vx)
        z = _gate_fwd(y.detach(), qg[..., H * D:])
        ent.update(qg=qg, kv=kv, rq=rq, rk=rk, q=q, kx=kx, vx=vx, y=y, z=z, tab=tab, qs=qs)
        return F.linear(z, a.wo.weight), v

    def _attn_bwd(s, blk, g16, h, ent, v1, gv1):
        a, c = blk.attn, s.c; tr = s._attn_tr(blk)
        B, T, d = g16.shape; N = B * T; H, K, D = c.n_head, c.n_kv, c.head_dim
        cos, sin = ent["tab"]; qg, kv, y = ent["qg"], ent["kv"], ent["y"]
        g2 = g16.reshape(N, d); z = ent.pop("z")
        if tr: a.wo.weight.grad.addmm_(g2.t(), z.reshape(N, H * D))
        del z
        gy, gg = _gate_bwd((g2 @ a.wo.weight).reshape(B, T, H * D), y.detach(), qg[..., H * D:])
        gq, gkx, gvx = torch.autograd.grad(y, (ent["q"], ent["kx"], ent["vx"]), gy)
        if ent.get("qs") is not None: gq = (gq * ent["qs"]).to(BF)                            # through q' = q * factor
        gqg, gqn = _qg_bwd(gq, qg[..., :H * D].reshape(B, T, H, D), ent["rq"], a.qn.weight, cos, sin, gg)
        kin = kv[..., :K * D].reshape(B, T, K, D)
        if v1 is None: gkv, gkn = _kv_bwd0(gkx, gvx, kin, ent["rk"], a.kn.weight, cos, sin, gv1, K)
        else:
            gkv, gkn, g1, gl = _kv_bwd(gkx, gvx, kin, ent["rk"], a.kn.weight, cos, sin, kv[..., K * D:].reshape(B, T, K, D), v1, a.lam, K); gv1.add_(g1)
            if tr: a.lam.grad.add_(gl.reshape(a.lam.shape))
        gqg = gqg.reshape(N, -1); gkv = gkv.reshape(N, -1)
        if tr:
            a.qn.weight.grad.add_(gqn); a.kn.weight.grad.add_(gkn); h2 = h.reshape(N, d)
            a.wqg.weight.grad.addmm_(gqg.t(), h2); a.wkv.weight.grad.addmm_(gkv.t(), h2)
        return torch.addmm(gqg @ a.wqg.weight, gkv, a.wkv.weight).reshape(B, T, d)

    # ---- one layer forward (used by the first pass and by the recomputation)
    def _layer_fwd(s, li, blk, blocks, x, h, r, v1, ent, B, T):
        m, c = s.m, s.c; N = B * T; d = c.d
        ent["h1"] = h; ent["r1"] = r
        a, v = s._attn_fwd(blk, h, s._tg if blk.is_global else s._tl, v1, ent)
        wn = blocks[li + 1].n1.weight if li + 1 < len(blocks) else m.norm.weight
        if blk.is_moe:
            f = blk.ffn
            x, h2, r2, logits = _add_normroute(x, a, blk.n2.weight, f.router)
            hN = h2.reshape(N, d)
            sc = torch.sigmoid(logits.reshape(N, -1))
            idx = torch.topk(sc + f.bias, c.moe_top_k, dim=-1).indices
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
        return x, h, r, v

    # ---- one training step
    @torch.no_grad()
    def step(s, tokens, weights=None, denom=None, backward=True):
        """Forward + backward on tokens (B, T). weights None: next-token loss over all B*(T-1) targets, divided by denom (default: their
        number). Otherwise sum(weights * nll) / denom. Gradients are added to .grad of the trained weights. Returns (loss contribution,
        supervised tokens). backward=False: loss only (keep_nll collects the per-target losses)."""
        m, c = s.m, s.c; B, T = tokens.shape; N = B * T; d = c.d; dev = tokens.device; tr = s.train
        s.ensure_grads()
        s._tl, s._tg = s._rope_tab(T, c.rope_theta, dev), s._rope_tab(T, c.rope_theta_global or c.rope_theta, dev)
        blocks = list(m.blocks); nb = len(blocks)
        rec = on_cpu = False
        if backward:
            avail = s._avail() - s.reserve - N * HEAD_PER_TOKEN
            rec = s.recompute is True or (s.recompute == "auto" and nb * N * TAPE_PER_TOKEN > avail)
            if rec:
                need = (nb - s.low) * N * d * 4
                on_cpu = s.ckpt == "cpu" or (s.ckpt == "auto" and need + N * TAPE_PER_TOKEN > avail)
        s.last = dict(recompute=rec, ckpt_cpu=on_cpu)
        x = m.emb(tokens).float() * (d ** .5)
        h, r = _norm0(x, blocks[0].n1.weight)
        v1 = None; tape = []; s._tape_grad = backward and not rec
        for li, blk in enumerate(blocks):
            ent = {}
            if rec: tape.append(s._put(x, li, on_cpu) if li >= s.low else None)
            x, h, r, v = s._layer_fwd(li, blk, blocks, x, h, r, v1, ent, B, T)
            if v1 is None: v1 = v
            if backward and not rec: tape.append(ent)
            del ent
        del x
        Wh = m.head.weight
        pos = torch.arange(N, device=dev).view(B, T)[:, :-1].reshape(-1); tgt = tokens[:, 1:].reshape(-1)
        if weights is None:
            nsup = pos.numel(); wt = torch.full((nsup,), 1.0 / (denom or nsup), device=dev)
        else:
            wt = weights.reshape(-1).float(); keep = wt.nonzero().squeeze(1); nsup = keep.numel()
            pos, tgt, wt = pos[keep], tgt[keep], wt[keep] / (denom or max(1, nsup))
        hd = h.reshape(N, d).index_select(0, pos); n = pos.numel()
        gflat = torch.empty(n, d, device=dev, dtype=BF) if backward else None
        acc = torch.zeros(Wh.shape, device=dev) if ("emb" in tr and backward) else None
        total = torch.zeros((), device=dev)
        for o in range(0, n, s.loss_chunk):
            hc = hd[o:o + s.loss_chunk]
            nll, gz = _ce_grad(F.linear(hc, Wh), tgt[o:o + s.loss_chunk], wt[o:o + s.loss_chunk], float(c.softcap))
            total += (nll * wt[o:o + s.loss_chunk]).sum()
            if s.keep_nll is not None: s.keep_nll.append(nll)
            if not backward: continue
            if acc is not None: acc += torch.mm(gz.t(), hc)
            gflat[o:o + s.loss_chunk] = gz @ Wh
        if not backward:
            tape.clear(); return float(total), nsup
        gh = torch.zeros(N, d, device=dev, dtype=BF).index_copy_(0, pos, gflat).view(B, T, d); del gflat, hd
        gx, g16, gw = _norm_bwd0(gh, h, r, m.norm.weight); del gh, h, r
        if "norm" in tr: m.norm.weight.grad.add_(gw)
        gv1 = torch.zeros(B, T, c.n_kv, c.head_dim, device=dev)
        s._tape_grad = True
        for li in range(nb - 1, s.low - 1, -1):
            blk = blocks[li]
            if rec:
                xi = s._get(tape.pop(), dev); hi, ri = _norm0(xi, blk.n1.weight); ent = {}
                s._layer_fwd(li, blk, blocks, xi, hi, ri, None if li == 0 else v1, ent, B, T); del xi, hi, ri
            else: ent = tape.pop()
            h2 = ent["h2"]; hN = h2.reshape(N, d)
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
        tape.clear()
        if acc is not None:
            acc.index_add_(0, tokens.reshape(-1), gx.reshape(N, d) * (d ** .5)); Wh.grad.add_(acc)
        return float(total), nsup
