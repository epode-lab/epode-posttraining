"""Epode MoE language model for Hugging Face transformers (AutoModelForCausalLM with trust_remote_code).
One file for the whole family (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B); the config selects the size.
Attention is PyTorch SDPA (no FlashAttention needed); the optional Triton kernels are used on CUDA when Triton is
installed and the hidden size is a power of two, otherwise the plain torch paths (same math and dtypes).
Tested with PyTorch 2.10 and transformers 4.57.

A faithful port of the training model (keyframe_train_take5_v4.Model + kf12_model.Model12), for evaluation
harnesses (OLMES, lm-eval-harness) and release:
  * tied embedding, input scaled by sqrt(d); final RMSNorm; logits soft-capped: cap * tanh(z / cap)
  * attention: fused [q; gate] and [k; v] projections, per-head RMSNorm on q and k before RoPE, GQA, output gated by
    sigmoid(gate); value residual from layer 1 on: v <- lerp(v, v_layer0, lam)
  * sliding-window (local) layers and global layers: global every `global_every`-th layer and the last layer
  * MoE layers after `n_dense` dense layers: sigmoid router (fp32), top-k selection on score + balancing bias, weights =
    selected scores renormalized; SwiGLU experts (E, 2F, d) / (E, d, F); one shared SwiGLU expert
Module and parameter names match the training checkpoints, so weights load without renaming (emb.base.* -> emb.*).
KV cache: transformers DynamicCache (layer 0's values are the value-residual source for every later layer).
Inference paths (same math and dtypes; switches below; checks: check_fused.py on GPU, check_fused_cpu.py in the interpreter):
  * <= EPODE_MOE_DENSE_MAX tokens per layer: Triton experts that read only the chosen experts (EPODE_MOE_FUSED)
  * more tokens: grouped-GEMM experts (torch._grouped_mm); EPODE_FUSED_PREFILL adds fused q/k norm + RoPE, band-limited
    flash attention and fused norms around them
  * greedy generate (EPODE_FAST_GEN): one CUDA graph per call over static KV buffers; EPODE_FUSED_STEP runs that step as
    Triton kernels (~14 per layer), otherwise as the torch decode step
"""
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedModel, GenerationMixin
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
try:
    from .configuration_epode import EpodeConfig
except ImportError:                                 # imported as a plain module
    from configuration_epode import EpodeConfig



class RMSNorm(nn.Module):
    """RMSNorm computed in fp32 with fp32 epsilon, as in training and evaluation (fp32 residual stream)."""
    def __init__(s, d):
        super().__init__()
        s.weight = nn.Parameter(torch.ones(d))

    def forward(s, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + torch.finfo(torch.float32).eps) * s.weight.float()


def lin(x, w):
    return F.linear(x.to(w.dtype), w)


def _rope(c, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, c.head_dim, 2, device=device).float() / c.head_dim))
    return inv


def apply_rope(x, pos, inv):                       # x (B, T, H, D), pos (B, T)
    f = pos.float()[..., None] * inv                # (B, T, D/2)
    cos, sin = f.cos()[:, :, None], f.sin()[:, :, None]
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attn(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.c, hd = c, c.head_dim
        s.wqg = nn.Linear(c.d, 2 * c.n_head * hd, bias=False)
        s.wkv = nn.Linear(c.d, 2 * c.n_kv * hd, bias=False)
        s.wo = nn.Linear(c.n_head * hd, c.d, bias=False)
        s.qn, s.kn = RMSNorm(hd), RMSNorm(hd)
        s.lam = nn.Parameter(torch.tensor(0.5)) if layer > 0 else None
        s.layer = layer

    def forward(s, x, pos, inv, mask, v1, cache):
        c, B, T = s.c, x.size(0), x.size(1)
        if FUSED_PREFILL and x.is_cuda:
            return s._forward_fused(x, pos, inv, mask, v1, cache)
        q, g = lin(x, s.wqg.weight).split(c.n_head * c.head_dim, -1)
        k, v = lin(x, s.wkv.weight).split(c.n_kv * c.head_dim, -1)
        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)
        k = apply_rope(s.kn(k.view(B, T, c.n_kv, -1)), pos, inv)
        v = v.view(B, T, c.n_kv, -1)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), s.lam.float())
        q, k, v = (t.transpose(1, 2).to(s.wo.weight.dtype) for t in (q, k, v))
        if cache is not None:
            k, v = cache.update(k, v, s.layer)
        G = c.n_head // c.n_kv
        if GQA_FOLD and G > 1:
            # each KV head's G query heads folded into the query axis (B, n_kv, G*T, D): the memory-efficient kernel takes
            # the boolean mask but not enable_gqa, which falls back to the math kernel with K/V copied G times per call
            qf = q.reshape(B, c.n_kv, G * T, c.head_dim)
            mf = mask.repeat(1, 1, G, 1) if mask is not None and mask.size(-2) == T else mask
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(qf, k, v, attn_mask=mf).reshape(B, c.n_head, T, c.head_dim)
        else:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):   # cuDNN has no masked kernel on some GPUs (B300)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
        return lin(y, s.wo.weight).float(), v1

    def _forward_fused(s, x, pos, inv, mask, v1, cache):
        """forward() with _k_prep_seq and either _k_flash (band-limited attention + gate) or SDPA + _k_gate_seq, around the
        same projections and cache update. Returns the output projection in bf16 (Block._forward_fused adds it to the fp32
        residual) and v1 = layer 0's values as (B*T, n_kv, D) bf16."""
        c, B, T = s.c, x.size(0), x.size(1)
        N, HQ, HK, HD = B * T, c.n_head, c.n_kv, c.head_dim
        dt = s.wo.weight.dtype
        qg = _lin(x.to(dt), s.wqg.weight, getattr(s, '_qg8', None)).reshape(N, -1)
        kv = _lin(x.to(dt), s.wkv.weight, getattr(s, '_kv8', None)).reshape(N, -1)
        q = torch.empty(B, HQ, T, HD, device=x.device, dtype=dt)
        k = torch.empty(B, HK, T, HD, device=x.device, dtype=dt)
        v = torch.empty_like(k)
        first = v1 is None
        if first:
            v1 = torch.empty(N, HK, HD, device=x.device, dtype=dt)
        BT = 32
        _k_prep_seq[(triton.cdiv(N, BT), HQ + 2 * HK)](qg, kv, pos.reshape(-1), inv, s.qn.weight, s.kn.weight,
                                                      s.qn.weight if first else s.lam, v1, q, k, v, N, T, _EPS,
                                                      HQ=HQ, HK=HK, HD=HD, BT=BT, FIRST=first)
        if cache is not None:
            k, v = cache.update(k, v, s.layer)
        G = HQ // HK
        out = torch.empty(N, HQ * HD, device=x.device, dtype=dt)
        if isinstance(mask, _FlashMask):
            S, km = k.size(2), mask.km
            BM = 128
            _k_flash[(triton.cdiv(T, BM // G), B * HK)](q, k, v, km if km is not None else q, qg, out, T, S, S - T, HD ** -0.5,
                                                        c.window, k.stride(0), k.stride(1), k.stride(2),
                                                        km.stride(0) if km is not None else 0, HQ=HQ, HK=HK, HD=HD, BM=BM, BN=64,
                                                        LOCAL=not s.is_global, HAS_KM=km is not None, num_warps=8, num_stages=2)
            return _lin(out.view(B, T, -1), s.wo.weight, getattr(s, '_wo8', None)), v1
        if GQA_FOLD and G > 1:
            qf = q.reshape(B, HK, G * T, HD)
            mf = mask.repeat(1, 1, G, 1) if mask is not None and mask.size(-2) == T else mask
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(qf, k, v, attn_mask=mf).reshape(B, HQ, T, HD)
        else:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        _k_gate_seq[(triton.cdiv(N, BT), HQ)](y, qg, out, N, T, y.stride(0), y.stride(1), y.stride(2), HQ=HQ, HD=HD, BT=BT)
        return _lin(out.view(B, T, -1), s.wo.weight, getattr(s, '_wo8', None)), v1

    def static_step(s, x, pos, inv, mask, v1, kb, vb, wpos, Lb):
        """forward() for one new token per sequence with static KV buffers kb, vb (B, n_kv, L, D): the token's K/V go to
        position wpos (a device tensor), attention covers positions < Lb (mask (B, 1, 1, Lb) excludes the rest)."""
        c, B, T = s.c, x.size(0), 1
        q, g = lin(x, s.wqg.weight).split(c.n_head * c.head_dim, -1)
        k, v = lin(x, s.wkv.weight).split(c.n_kv * c.head_dim, -1)
        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)
        k = apply_rope(s.kn(k.view(B, T, c.n_kv, -1)), pos, inv)
        v = v.view(B, T, c.n_kv, -1)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), s.lam.float())
        q, k, v = (t.transpose(1, 2).to(s.wo.weight.dtype) for t in (q, k, v))
        kb.index_copy_(2, wpos, k); vb.index_copy_(2, wpos, v)
        K, V = kb[:, :, :Lb], vb[:, :, :Lb]
        G = c.n_head // c.n_kv
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            if G > 1:
                y = F.scaled_dot_product_attention(q.reshape(B, c.n_kv, G * T, c.head_dim), K, V,
                                                   attn_mask=mask.expand(B, 1, G * T, Lb)).reshape(B, c.n_head, T, c.head_dim)
            else:
                y = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
        return lin(y, s.wo.weight).float(), v1


class MLP(nn.Module):
    def __init__(s, d, ff):
        super().__init__()
        s.w13 = nn.Linear(d, 2 * ff, bias=False)
        s.w2 = nn.Linear(ff, d, bias=False)

    def forward(s, x):
        a, b = lin(x, s.w13.weight).chunk(2, -1)
        return lin(F.silu(a) * b, s.w2.weight)


# Up to this many (token, expert) pairs per layer the experts run as two batched matmuls over a zero-padded
# (expert, capacity, d) tensor instead of a Python loop of up to 2 x n_exp small GEMMs: generation at batch 64-256 is
# launch-bound in the loop (~0.5 s per decode step on an A40 with all 44 experts in use). Same math and dtypes
# (bf16 GEMM inputs, fp32 combine); results agree with the loop to bf16 rounding (check_moe_bmm). EPODE_MOE_BMM_MAX=0
# turns it off.
MOE_BMM_MAX = int(os.environ.get('EPODE_MOE_BMM_MAX', '16384'))
# Up to this many tokens per layer (decoding: one per sequence) every expert runs on every token and the gate weights
# of unselected experts are zero: fixed shapes and no host sync, so the CPU can queue the next layers while the GPU
# works (the bmm path stops once per layer to size its padded tensor). EPODE_MOE_DENSE_MAX=0 turns it off.
MOE_DENSE_MAX = int(os.environ.get('EPODE_MOE_DENSE_MAX', '256'))
# Greedy generation with CUDA graphs (EpodeForCausalLM.generate): the prompt runs eagerly, then every decode step is
# one graph replay over static KV buffers, instead of ~2,600 kernel launches; with FUSED_STEP (default) the step is the
# Triton decoder and one graph serves the whole call. Falls back to transformers' generate for sampling, beams, CPU,
# right padding or batches above 256. On by default since 2026-11-14 (checked end to end in lm-eval: GSM8K 8-shot CoT
# and HumanEval item by item against the reference runs, reports/fused_moe_7b.md); EPODE_FAST_GEN=0 turns it off.
FAST_GEN = os.environ.get('EPODE_FAST_GEN', '1') != '0'
# Above MOE_DENSE_MAX tokens (prefill, scoring) the routed experts run as two grouped GEMMs (torch._grouped_mm, offsets kept on
# the GPU: no padding, no host sync, any number of pairs) instead of the padded bmm / per-expert loop. Checked against the loop
# on real text (tools/fastmoe/fastmoe_check.py: differences within the loop's own batch-split noise). EPODE_MOE_GROUPED=0 or
# a torch without _grouped_mm falls back to the bmm / loop paths.
MOE_GROUPED = os.environ.get('EPODE_MOE_GROUPED', os.environ.get('KF_MOE_GROUPED', '1')) != '0' and hasattr(torch, '_grouped_mm')
# grouped-query attention without the enable_gqa fallback (see Attn.forward); EPODE_GQA_FOLD=0 restores enable_gqa
GQA_FOLD = os.environ.get('EPODE_GQA_FOLD', '1') != '0'

# ---------------------------------------------------------------------------------------------------------------------
# Triton kernels for small token counts (decoding). Only the 4 chosen experts of each token are read, instead of all 44:
#   route  sigmoid + top-k on score + bias + renormalized weights of the fp32 router logits (cuBLAS, as the torch path)
#   align  (token, expert) pairs grouped by expert, each group padded to BM rows; sizes stay on the GPU (no host sync)
#   up     gathered rows x W13[e] for both halves, SwiGLU in the epilogue    down   rows x W2[e]
#   combine  sum_j w_j * out_j + shared expert (+ residual and the next RMSNorm in the decoder)
# Same dtypes as the torch paths (bf16 GEMM inputs, fp32 accumulate, bf16 GEMM outputs, fp32 router / norms / residual).
# EPODE_MOE_FUSED=0 restores the dense small-batch path. The decoder (EPODE_FUSED_STEP, used by FAST_GEN) adds fused RMSNorm,
# q/k norm + RoPE + value residual + KV write, and a split-KV decode attention with the sigmoid output gate: about 14 kernels
# per layer instead of ~100, one CUDA graph per generate call. EPODE_FUSED_STEP=0 restores the torch decode step.
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except Exception:                                   # no Triton: the torch paths are used
    triton = None
MOE_FUSED = os.environ.get('EPODE_MOE_FUSED', '1') != '0' and triton is not None
FUSED_STEP = os.environ.get('EPODE_FUSED_STEP', '1') != '0' and triton is not None
# forward() (prefill, scoring): q/k norm + RoPE + value residual in one kernel, fused RMSNorm + residual, MoE combine by
# gather (no fp32 copies or atomic scatter), one-pass logit softcap, instead of ~40 fp32 elementwise passes per layer. On by
# default since 2026-11-14 (argmax agreement and ARC / PIQA / WinoGrande / OBQA item by item within noise,
# reports/fused_moe_7b.md); EPODE_FUSED_PREFILL=0 restores the torch forward.
FUSED_PREFILL = os.environ.get('EPODE_FUSED_PREFILL', '1') != '0' and triton is not None
# with FUSED_PREFILL: routed experts above MOE_DENSE_MAX tokens as Triton grouped GEMMs (_moe_grouped_triton) instead of
# torch._grouped_mm (one CUTLASS GEMM per expert on sm_120, separate gather and SwiGLU); EPODE_MOE_TGROUPED=0 keeps _grouped_mm
MOE_TGROUPED = os.environ.get('EPODE_MOE_TGROUPED', '1') != '0'
# with FUSED_PREFILL: causal / sliding-window / padding attention as one Triton flash kernel that reads only the key blocks
# inside each query block's band (masked SDPA computes all T x T scores), gate fused; EPODE_FUSED_ATTN=0 keeps SDPA
FUSED_ATTN = os.environ.get('EPODE_FUSED_ATTN', '1') != '0'
# decoder: the shared expert on a second stream inside the CUDA graph, overlapping routing and the routed experts
# (same kernels, same results); EPODE_DECODE_STREAMS=0 keeps one stream
DECODE_STREAMS = os.environ.get('EPODE_DECODE_STREAMS', '1') != '0'
# FP8 weights (opt-in, changes the numerics beyond kernel noise; quality report needed): every projection, the shared and
# routed experts and the dense MLPs read a float8 e4m3 copy with per-output-row scales (W8A16: dequantized to bf16 in the
# kernel, activations / accumulation / rounding as in bf16). The embedding / head and the fp32 router stay unchanged.
# EPODE_FP8=1 turns it on for the fused paths (decoder and FUSED_PREFILL); the bf16 weights stay for the other paths.
FP8 = os.environ.get('EPODE_FP8', '0') == '1' and triton is not None
# with FP8: large GEMMs (prefill, scoring: more than 64 rows) keep the bf16 weights by default, because W8A16 dequant in a
# compute-bound GEMM is slower than cuBLAS bf16 (bench_speed 2026-11-14: prefill 83k FP8 vs 94k bf16, decode b1 550 vs 381);
# EPODE_FP8_PREFILL=1 uses the FP8 copy there too
FP8_PREFILL = os.environ.get('EPODE_FP8_PREFILL', '0') == '1'
FUSED_MAX_B = 256                                    # decoder batches up to this size (align sorts <= 1024 pairs in one program)
_EPS = torch.finfo(torch.float32).eps
_INTERP = os.environ.get('TRITON_INTERPRET') == '1'   # CPU interpreter (check_fused_cpu.py): fp32 dots

if triton is not None:
    # accurate libdevice expf / cosf / sinf / rsqrtf, the functions torch's CUDA kernels call; the CPU interpreter
    # (TRITON_INTERPRET=1, check_fused_cpu.py) has no libdevice
    _math = tl if _INTERP else libdevice
    _IC = tl.constexpr(_INTERP)           # jit code may only read constexpr globals

    @triton.jit
    def _dot(a, b, acc):                  # the interpreter's bf16 tl.dot is broken: exact fp32 products there
        if _IC:
            return tl.dot(a.to(tl.float32), b.to(tl.float32), acc)
        return tl.dot(a, b, acc)

    @triton.jit
    def _exp(x):
        return _math.exp(x)

    @triton.jit
    def _rsqrt(x):
        return _math.rsqrt(x)

    @triton.jit
    def _cos(x):
        return _math.cos(x)

    @triton.jit
    def _sin(x):
        return _math.sin(x)

    @triton.jit
    def _tanh(x):
        return _math.tanh(x)

    @triton.jit
    def _k_softcap(Z, OUT, cap, N, BLOCK: tl.constexpr):
        # logits: cap * tanh(float(z) / cap), as EpodeForCausalLM.forward (one pass instead of four over the fp32 logits)
        o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = o < N
        z = tl.load(Z + o, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + o, cap * _tanh(z / cap), mask=m)

    @triton.jit
    def _k_rms(X, A, W, XO, H32, H16, eps, D: tl.constexpr, HAS_A: tl.constexpr, OUT32: tl.constexpr, OUT16: tl.constexpr):
        # x (+= a) ; h = x * rsqrt(mean(x^2) + eps) * w   (RMSNorm.forward; h in fp32 and/or bf16 = lin()'s cast)
        r = tl.program_id(0).to(tl.int64) * D
        o = tl.arange(0, D)
        x = tl.load(X + r + o)
        if HAS_A:
            x = x + tl.load(A + r + o).to(tl.float32)
            tl.store(XO + r + o, x)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o)
        if OUT32:
            tl.store(H32 + r + o, h)
        if OUT16:
            tl.store(H16 + r + o, h.to(tl.bfloat16))

    @triton.jit
    def _k_embed_rms(TOK, EMB, W, XO, H16, scale, eps, D: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, D)
        x = tl.load(EMB + tl.load(TOK + b).to(tl.int64) * D + o).to(tl.float32) * scale
        tl.store(XO + b * D + o, x)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o)
        tl.store(H16 + b * D + o, h.to(tl.bfloat16))

    @triton.jit
    def _k_route(LOGIT, BIAS, IDX, WT, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr):
        # router logits (T, E) fp32 from the same F.linear call as MoE.forward; scores = sigmoid; top-K of scores + bias;
        # weights = chosen scores / their sum
        t = tl.program_id(0).to(tl.int64)
        oe = tl.arange(0, EP)
        me = oe < E
        acc = tl.load(LOGIT + t * E + oe, mask=me, other=0.0)
        s = 1.0 / (1.0 + _exp(-acc))
        sel = tl.where(me, s + tl.load(BIAS + oe, mask=me, other=0.0), float('-inf'))
        ok = tl.arange(0, K)
        ids = tl.zeros([K], dtype=tl.int32)
        ws = tl.zeros([K], dtype=tl.float32)
        for j in tl.static_range(K):
            mx = tl.max(sel, 0)
            i = tl.min(tl.where(sel == mx, oe, EP), 0)
            ids = tl.where(ok == j, i, ids)
            ws = tl.where(ok == j, tl.sum(tl.where(oe == i, s, 0.0), 0), ws)
            sel = tl.where(oe == i, float('-inf'), sel)
        tl.store(IDX + t * K + ok, ids)
        tl.store(WT + t * K + ok, ws / tl.sum(ws, 0))

    @triton.jit
    def _k_align(IDX, SORTED, BEXP, NB, SCR, P, E: tl.constexpr, EP: tl.constexpr, PB: tl.constexpr, BM: tl.constexpr,
                 MAXB: tl.constexpr, MAXBP: tl.constexpr, FB: tl.constexpr):
        # pairs p = t*K + j grouped by expert (stable), each expert's rows padded to a multiple of BM with the sentinel P;
        # BEXP[b] = expert of row block b (-1 past the last block), NB = number of blocks. One program, sizes on the GPU.
        op = tl.arange(0, PB)
        mp = op < P
        e = tl.load(IDX + op, mask=mp, other=EP - 1)              # padding lanes land in the spare bin EP-1 (E < EP)
        oe = tl.arange(0, EP)
        cnt = tl.where(oe < E, tl.histogram(e, EP), 0)
        pad = (cnt + BM - 1) // BM * BM
        end_pad = tl.cumsum(pad, 0)
        end_c = tl.cumsum(cnt, 0)
        tl.store(SCR + oe, (end_pad - pad) - (end_c - cnt))        # padded start - unpadded start, per expert
        nblk = tl.sum(pad, 0) // BM
        tl.store(NB, nblk)
        ob = tl.arange(0, MAXBP)
        be = tl.sum((end_pad[None, :] <= (ob * BM)[:, None]).to(tl.int32), 1)
        tl.store(BEXP + ob, tl.where(ob < nblk, be, -1), mask=ob < MAXB)
        for s0 in tl.static_range(0, MAXB * BM, FB):
            os_ = s0 + tl.arange(0, FB)
            tl.store(SORTED + os_, tl.full([FB], 0, tl.int32) + P, mask=os_ < MAXB * BM)
        ks = tl.sort(tl.where(mp, e * PB + op, EP * PB + op))   # by expert, then pair index; padding lanes last
        tl.debug_barrier()
        es = ks // PB
        off = tl.load(SCR + es, mask=mp, other=0)
        tl.store(SORTED + op + off, ks % PB, mask=mp)

    @triton.jit
    def _k_moe_up(X, W13, SORTED, BEXP, NB, ACT, P, sx, S13, D: tl.constexpr, F: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, X32: tl.constexpr, W8: tl.constexpr):
        # ACT[p] = bf16(silu(bf16(x W1^T)) * bf16(x W3^T)) for the rows of one expert block, BN columns of each half.
        # W8: W13 is float8 e4m3 with one fp32 scale per output row in S13 (E, 2F); exact bf16 dequant, scale after the dot
        NT: tl.constexpr = F // BN
        pid = tl.program_id(0)
        b = pid // NT
        n = pid % NT
        if b < tl.load(NB):
            e = tl.load(BEXP + b).to(tl.int64)
            pair = tl.load(SORTED + b * BM + tl.arange(0, BM))
            mrow = pair < P
            tok = (pair // K).to(tl.int64)
            on = n * BN + tl.arange(0, BN)
            ok = tl.arange(0, BK)
            xp = X + tok[:, None] * sx + ok[None, :]
            wg = W13 + e * (2 * F * D) + on[None, :] * D + ok[:, None]
            ag = tl.zeros([BM, BN], dtype=tl.float32)
            au = tl.zeros([BM, BN], dtype=tl.float32)
            for k0 in range(0, D, BK):
                a = tl.load(xp, mask=mrow[:, None], other=0.0)
                if X32:
                    a = a.to(tl.bfloat16)
                if W8:
                    ag = _dot(a, tl.load(wg).to(tl.bfloat16), ag)
                    au = _dot(a, tl.load(wg + F * D).to(tl.bfloat16), au)
                else:
                    ag = _dot(a, tl.load(wg), ag)
                    au = _dot(a, tl.load(wg + F * D), au)
                xp += BK
                wg += BK
            if W8:
                ag = ag * tl.load(S13 + e * (2 * F) + on)[None, :]
                au = au * tl.load(S13 + e * (2 * F) + F + on)[None, :]
            g = ag.to(tl.bfloat16).to(tl.float32)
            u = au.to(tl.bfloat16).to(tl.float32)
            act = (g / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32) * u
            tl.store(ACT + pair.to(tl.int64)[:, None] * F + on[None, :], act.to(tl.bfloat16), mask=mrow[:, None])

    @triton.jit
    def _k_moe_down(ACT, W2, SORTED, BEXP, NB, OUT, P, S2, D: tl.constexpr, F: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, W8: tl.constexpr):
        # OUT[p] = bf16(ACT[p] W2[e]^T) for the rows of one expert block, BN output columns
        NT: tl.constexpr = D // BN
        pid = tl.program_id(0)
        b = pid // NT
        n = pid % NT
        if b < tl.load(NB):
            e = tl.load(BEXP + b).to(tl.int64)
            pair = tl.load(SORTED + b * BM + tl.arange(0, BM))
            mrow = pair < P
            pr = pair.to(tl.int64)
            on = n * BN + tl.arange(0, BN)
            ok = tl.arange(0, BK)
            ap = ACT + pr[:, None] * F + ok[None, :]
            wp = W2 + e * (D * F) + on[None, :] * F + ok[:, None]
            acc = tl.zeros([BM, BN], dtype=tl.float32)
            for k0 in range(0, F, BK):
                if W8:
                    acc = _dot(tl.load(ap, mask=mrow[:, None], other=0.0), tl.load(wp).to(tl.bfloat16), acc)
                else:
                    acc = _dot(tl.load(ap, mask=mrow[:, None], other=0.0), tl.load(wp), acc)
                ap += BK
                wp += BK
            if W8:
                acc = acc * tl.load(S2 + e * D + on)[None, :]
            tl.store(OUT + pr[:, None] * D + on[None, :], acc.to(tl.bfloat16), mask=mrow[:, None])

    @triton.jit
    def _k_lin8(X, WQ, S, Y, M, N, sx, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # Y (M, N) = bf16(X @ (WQ * S)^T): X bf16 (M, K) rows sx apart, WQ float8 e4m3 (N, K), S fp32 (N,) per output row;
        # the dequant is exact in bf16, the scale is applied to the fp32 accumulator (as F.linear with the dequantized weight)
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        mm = om < M
        mn = on < N
        xp = X + om.to(tl.int64)[:, None] * sx + ok[None, :]
        wp = WQ + on.to(tl.int64)[None, :] * K + ok[:, None]
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            acc = _dot(tl.load(xp, mask=mm[:, None], other=0.0), tl.load(wp, mask=mn[None, :], other=0.0).to(tl.bfloat16), acc)
            xp += BK
            wp += BK
        acc = acc * tl.load(S + on, mask=mn, other=0.0)[None, :]
        tl.store(Y + om.to(tl.int64)[:, None] * N + on[None, :], acc.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _k_combine(OUT, WT, SH, X, W, XO, H16, Y, INV, eps, D: tl.constexpr, K: tl.constexpr, RESID: tl.constexpr,
                   HAS_INV: tl.constexpr):
        # y = sum_j w_j * out_j + shared ; decoder: x += y and h16 = RMSNorm_next(x) ; else Y = y. With HAS_INV the rows of
        # OUT are in expert order and INV[t*K + j] is the row of pair (t, j) (prefill: grouped GEMM output, no scatter)
        t = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, D)
        y = tl.zeros([D], dtype=tl.float32)
        for j in tl.static_range(K):
            if HAS_INV:
                row = tl.load(INV + t * K + j).to(tl.int64)
            else:
                row = t * K + j
            y += tl.load(WT + t * K + j) * tl.load(OUT + row * D + o).to(tl.float32)
        y = y + tl.load(SH + t * D + o).to(tl.float32)
        if RESID:
            x = tl.load(X + t * D + o) + y
            tl.store(XO + t * D + o, x)
            h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o)
            tl.store(H16 + t * D + o, h.to(tl.bfloat16))
        else:
            tl.store(Y + t * D + o, y)

    @triton.jit
    def _k_silu_mul(Y, ACT, F: tl.constexpr, BF: tl.constexpr):
        # MLP: a, b = Y.chunk(2) ; bf16(silu(a)) * b, rounded like F.silu(a) * b in bf16
        t = tl.program_id(0).to(tl.int64)
        o = tl.program_id(1) * BF + tl.arange(0, BF)
        m = o < F
        a = tl.load(Y + t * (2 * F) + o, mask=m, other=0.0).to(tl.float32)
        b = tl.load(Y + t * (2 * F) + F + o, mask=m, other=0.0).to(tl.float32)
        s = (a / (1.0 + _exp(-a))).to(tl.bfloat16).to(tl.float32)
        tl.store(ACT + t * F + o, (s * b).to(tl.bfloat16), mask=m)

    @triton.jit
    def _k_prep(QKV, QW, KW, POS, INV, LAM, V1, Q, KC, VC, WPOS, s_cb, s_ch, eps, s_w,
                HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, FIRST: tl.constexpr):
        # one new token per sequence: per-head RMSNorm + RoPE of q (-> Q) and k (-> KC[wpos]); value residual lerp of v
        # with layer 0's v (-> VC[wpos]; layer 0 stores its v in V1). QKV rows: [q | gate | k | v]
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        H2: tl.constexpr = HD // 2
        row = QKV + b * (2 * HQ * HD + 2 * HK * HD)
        wp = tl.load(WPOS + b * s_w).to(tl.int64)            # s_w = 0: one write slot for all rows (generate); 1: per row
        if h < HQ + HK:
            o = tl.arange(0, H2)
            if h < HQ:
                base = row + h * HD
                w1 = tl.load(QW + o)
                w2 = tl.load(QW + H2 + o)
            else:
                base = row + 2 * HQ * HD + (h - HQ) * HD
                w1 = tl.load(KW + o)
                w2 = tl.load(KW + H2 + o)
            x1 = tl.load(base + o).to(tl.float32)
            x2 = tl.load(base + H2 + o).to(tl.float32)
            r = _rsqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) * (1.0 / HD) + eps)
            x1 = x1 * r * w1
            x2 = x2 * r * w2
            f = tl.load(POS + b).to(tl.float32) * tl.load(INV + o)
            cs = _cos(f)
            sn = _sin(f)
            y1 = (x1 * cs - x2 * sn).to(tl.bfloat16)
            y2 = (x1 * sn + x2 * cs).to(tl.bfloat16)
            if h < HQ:
                dst = Q + (b * HQ + h) * HD
            else:
                dst = KC + b * s_cb + (h - HQ) * s_ch + wp * HD
            tl.store(dst + o, y1)
            tl.store(dst + H2 + o, y2)
        else:
            hv = h - HQ - HK
            od = tl.arange(0, HD)
            v = tl.load(row + 2 * HQ * HD + HK * HD + hv * HD + od)
            if FIRST:
                tl.store(V1 + (b * HK + hv) * HD + od, v)
            else:
                lam = tl.load(LAM)
                vf = v.to(tl.float32)
                v1 = tl.load(V1 + (b * HK + hv) * HD + od).to(tl.float32)
                v = tl.where(tl.abs(lam) < 0.5, vf + lam * (v1 - vf), v1 - (v1 - vf) * (1.0 - lam)).to(tl.bfloat16)   # torch.lerp
            tl.store(VC + b * s_cb + hv * s_ch + wp * HD + od, v)

    @triton.jit
    def _k_attn(Q, KC, VC, PAD, WPOS, OP, MP, LP, s_cb, s_ch, scale, window, s_w,
                HK: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, HD: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr,
                LOCAL: tl.constexpr):
        # decode attention of the G query heads of KV head hk over cache slots [lo, wpos]: lo = left padding, and for local
        # layers wpos - window + 1. Split sp of NS covers a contiguous part; partial (acc, max, sum) go to OP/MP/LP.
        b = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1)
        sp = tl.program_id(2)
        wp = tl.load(WPOS + b * s_w).to(tl.int32)
        lo = tl.load(PAD + b).to(tl.int32)
        if LOCAL:
            lo = tl.maximum(lo, wp - window + 1)
        hi = wp + 1
        per = tl.cdiv(tl.cdiv(hi - lo, NS), BN) * BN
        s_lo = lo + sp * per
        s_hi = tl.minimum(hi, s_lo + per)
        og = tl.arange(0, GP)
        od = tl.arange(0, HD)
        mg = og < G
        q = tl.load(Q + (b * (HK * G) + hk * G + og[:, None]) * HD + od[None, :], mask=mg[:, None], other=0.0)
        m_i = tl.full([GP], float('-inf'), dtype=tl.float32)
        l_i = tl.zeros([GP], dtype=tl.float32)
        acc = tl.zeros([GP, HD], dtype=tl.float32)
        kb = KC + b * s_cb + hk * s_ch
        vb = VC + b * s_cb + hk * s_ch
        on = tl.arange(0, BN)
        for start in range(s_lo, s_hi, BN):
            kp = start + on
            mk = kp < s_hi
            k = tl.load(kb + kp[:, None].to(tl.int64) * HD + od[None, :], mask=mk[:, None], other=0.0)
            sc = tl.where(mk[None, :], _dot(q, tl.trans(k), tl.zeros([GP, BN], dtype=tl.float32)) * scale, float('-inf'))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            p = tl.exp(sc - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(vb + kp[:, None].to(tl.int64) * HD + od[None, :], mask=mk[:, None], other=0.0)
            acc = _dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
            m_i = m_new
        oi = ((b * HK + hk) * G + og) * NS + sp
        tl.store(OP + oi[:, None] * HD + od[None, :], acc, mask=mg[:, None])
        tl.store(MP + oi, m_i, mask=mg)
        tl.store(LP + oi, l_i, mask=mg)

    @triton.jit
    def _k_attn_out(OP, MP, LP, QKV, Y, HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, NS: tl.constexpr,
                    NSP: tl.constexpr):
        # merge the NS splits of one (sequence, query head); y = bf16(attn) * bf16(sigmoid(gate)), as Attn.forward
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        os_ = tl.arange(0, NSP)
        ms_ = os_ < NS
        od = tl.arange(0, HD)
        base = (b * HQ + h) * NS
        m = tl.load(MP + base + os_, mask=ms_, other=float('-inf'))
        lsum = tl.load(LP + base + os_, mask=ms_, other=0.0)
        mx = tl.max(m, 0)
        w = tl.where(m > float('-inf'), tl.exp(m - mx), 0.0)
        acc = tl.load(OP + (base + os_)[:, None] * HD + od[None, :], mask=ms_[:, None], other=0.0)
        o = tl.sum(acc * w[:, None], 0) / tl.sum(w * lsum, 0)
        g = tl.load(QKV + b * (2 * HQ * HD + 2 * HK * HD) + HQ * HD + h * HD + od).to(tl.float32)
        sg = (1.0 / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + (b * HQ + h) * HD + od, (o.to(tl.bfloat16).to(tl.float32) * sg).to(tl.bfloat16))

    @triton.jit
    def _k_prep_seq(QG, KV, POS, INV, QW, KW, LAM, V1, Q, K, V, N, T, eps,
                    HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, BT: tl.constexpr, FIRST: tl.constexpr):
        # forward(): rows n = b*T + t of QG (N, 2*HQ*HD) = [q | gate] and KV (N, 2*HK*HD) = [k | v]. Per-head RMSNorm + RoPE of
        # q and k, value residual of v (layer 0 stores its v in V1 (N, HK, HD)); outputs in SDPA layout Q (B, HQ, T, HD),
        # K, V (B, HK, T, HD). Same arithmetic as _k_prep.
        pid = tl.program_id(0)
        h = tl.program_id(1)
        H2: tl.constexpr = HD // 2
        n = (pid * BT + tl.arange(0, BT)).to(tl.int64)
        mn = n < N
        b = n // T
        t = n % T
        if h < HQ + HK:
            o = tl.arange(0, H2)
            if h < HQ:
                src = QG + n[:, None] * (2 * HQ * HD) + h * HD
                w1 = tl.load(QW + o)
                w2 = tl.load(QW + H2 + o)
                dst = Q + ((b * HQ + h) * T + t)[:, None] * HD
            else:
                src = KV + n[:, None] * (2 * HK * HD) + (h - HQ) * HD
                w1 = tl.load(KW + o)
                w2 = tl.load(KW + H2 + o)
                dst = K + ((b * HK + (h - HQ)) * T + t)[:, None] * HD
            x1 = tl.load(src + o[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(src + H2 + o[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            r = _rsqrt((tl.sum(x1 * x1, 1) + tl.sum(x2 * x2, 1)) * (1.0 / HD) + eps)
            x1 = x1 * r[:, None] * w1[None, :]
            x2 = x2 * r[:, None] * w2[None, :]
            f = tl.load(POS + n, mask=mn, other=0).to(tl.float32)[:, None] * tl.load(INV + o)[None, :]
            cs = _cos(f)
            sn = _sin(f)
            tl.store(dst + o[None, :], (x1 * cs - x2 * sn).to(tl.bfloat16), mask=mn[:, None])
            tl.store(dst + H2 + o[None, :], (x1 * sn + x2 * cs).to(tl.bfloat16), mask=mn[:, None])
        else:
            hv = h - HQ - HK
            od = tl.arange(0, HD)
            v = tl.load(KV + n[:, None] * (2 * HK * HD) + HK * HD + hv * HD + od[None, :], mask=mn[:, None], other=0.0)
            if FIRST:
                tl.store(V1 + (n * HK + hv)[:, None] * HD + od[None, :], v, mask=mn[:, None])
            else:
                lam = tl.load(LAM)
                vf = v.to(tl.float32)
                v1 = tl.load(V1 + (n * HK + hv)[:, None] * HD + od[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
                v = tl.where(tl.abs(lam) < 0.5, vf + lam * (v1 - vf), v1 - (v1 - vf) * (1.0 - lam)).to(tl.bfloat16)
            tl.store(V + ((b * HK + hv) * T + t)[:, None] * HD + od[None, :], v, mask=mn[:, None])

    @triton.jit
    def _k_gate_seq(Y, QG, OUT, N, T, s_yb, s_yh, s_yt, HQ: tl.constexpr, HD: tl.constexpr, BT: tl.constexpr):
        # OUT (N, HQ*HD) = bf16(y) * bf16(sigmoid(gate)): y (B, HQ, T, HD) from SDPA (strides given), gate = QG[:, HQ*HD:]
        pid = tl.program_id(0)
        h = tl.program_id(1)
        n = (pid * BT + tl.arange(0, BT)).to(tl.int64)
        mn = n < N
        b = n // T
        t = n % T
        od = tl.arange(0, HD)
        y = tl.load(Y + (b * s_yb + h * s_yh + t * s_yt)[:, None] + od[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        g = tl.load(QG + n[:, None] * (2 * HQ * HD) + HQ * HD + h * HD + od[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        sg = (1.0 / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + n[:, None] * (HQ * HD) + h * HD + od[None, :], (y * sg).to(tl.bfloat16), mask=mn[:, None])

    @triton.jit
    def _k_flash(Q, K, V, KM, QG, OUT, T, S, past, scale, window, s_kb, s_kh, s_ks, s_mb,
                 HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 LOCAL: tl.constexpr, HAS_KM: tl.constexpr):
        # prefill attention, the G = HQ/HK query heads of KV head hk packed as rows (position t0 + r // G, head r % G).
        # Query slot past + t sees key slots k <= past + t, k > past + t - window on local layers, KM[b, k] != 0; a row
        # with no such key sees itself (EpodeForCausalLM._masks). Only key blocks inside the causal / window band are read.
        # Epilogue: OUT[b*T + t, h*HD:] = bf16(attn) * bf16(sigmoid(gate)), gate from QG (B*T, 2*HQ*HD) (Attn.forward).
        G: tl.constexpr = HQ // HK
        BT: tl.constexpr = BM // G
        pid = tl.program_id(0)
        bk = tl.program_id(1)
        b = (bk // HK).to(tl.int64)
        hk = bk % HK
        r = tl.arange(0, BM)
        t = pid * BT + r // G
        h = hk * G + r % G
        mm = t < T
        qs = past + t
        od = tl.arange(0, HD)
        q = tl.load(Q + ((b * HQ + h) * T + t).to(tl.int64)[:, None] * HD + od[None, :], mask=mm[:, None], other=0.0)
        kb = K + b * s_kb + hk * s_kh
        vb = V + b * s_kb + hk * s_kh
        q_lo = past + pid * BT
        k_end = tl.minimum(q_lo + BT, past + T)
        if LOCAL:
            k_start = tl.maximum(0, q_lo - window + 1) // BN * BN
        else:
            k_start = q_lo * 0
        m_i = tl.full([BM], float('-inf'), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        on = tl.arange(0, BN)
        for start in range(k_start, k_end, BN):
            kp = start + on
            mk = kp < k_end
            k = tl.load(kb + kp.to(tl.int64)[:, None] * s_ks + od[None, :], mask=mk[:, None], other=0.0)
            sc = _dot(q, tl.trans(k), tl.zeros([BM, BN], dtype=tl.float32)) * scale
            ok = (kp[None, :] <= qs[:, None]) & mk[None, :]
            if LOCAL:
                ok = ok & (qs[:, None] - kp[None, :] < window)
            if HAS_KM:
                ok = ok & (tl.load(KM + b * s_mb + kp, mask=mk, other=0) != 0)[None, :]
            sc = tl.where(ok, sc, float('-inf'))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            m_s = tl.where(m_new > float('-inf'), m_new, 0.0)
            p = tl.exp(sc - m_s[:, None])
            alpha = tl.exp(m_i - m_s)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(vb + kp.to(tl.int64)[:, None] * s_ks + od[None, :], mask=mk[:, None], other=0.0)
            acc = _dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
            m_i = m_new
        vself = tl.load(vb + qs.to(tl.int64)[:, None] * s_ks + od[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        o = tl.where(l_i[:, None] > 0, acc / tl.maximum(l_i, 1e-30)[:, None], vself)
        n = (b * T + t).to(tl.int64)
        g = tl.load(QG + n[:, None] * (2 * HQ * HD) + HQ * HD + h[:, None] * HD + od[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        sg = (1.0 / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + n[:, None] * (HQ * HD) + h[:, None] * HD + od[None, :],
                 (o.to(tl.bfloat16).to(tl.float32) * sg).to(tl.bfloat16), mask=mm[:, None])


class _FlashMask:
    """What the fused prefill attention needs instead of the dense boolean masks: the 2-D key mask (or None)."""
    def __init__(s, attn_2d, S):
        s.km = attn_2d[:, :S].to(torch.int32).contiguous() if attn_2d is not None else None


def _np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


def _moe_routed(m, h32, h16):
    """Routed experts of MoE m for the rows of h32 (fp32 router input); expert GEMMs read h16 (bf16) when given, else h32
    cast to bf16 on load. Returns (out (T*K, d) bf16 per (token, choice), weights (T, K) fp32)."""
    c = m.c
    T, D, FF, E, K = h32.size(0), c.d, c.exp_ff, c.n_exp, c.moe_top_k   # FF: F is torch.nn.functional
    dev = h32.device
    EP = _np2(E + 1)
    idx = torch.empty(T, K, device=dev, dtype=torch.int32)
    wt = torch.empty(T, K, device=dev, dtype=torch.float32)
    logits = F.linear(h32, m.router)                  # fp32 cuBLAS, as MoE.forward: same logits, so the same experts
    _k_route[(T,)](logits, m.bias, idx, wt, E=E, EP=EP, K=K, num_warps=1)
    P = T * K
    PB, BM = max(16, _np2(P)), 16
    MAXB = min(triton.cdiv(PB, BM) + min(E, PB), triton.cdiv(PB + E * (BM - 1), BM))
    srt = torch.empty(MAXB * BM, device=dev, dtype=torch.int32)
    bexp = torch.empty(MAXB, device=dev, dtype=torch.int32)
    nb = torch.empty(1, device=dev, dtype=torch.int32)
    scr = torch.empty(EP, device=dev, dtype=torch.int32)
    _k_align[(1,)](idx, srt, bexp, nb, scr, P, E=E, EP=EP, PB=PB, BM=BM, MAXB=MAXB, MAXBP=_np2(MAXB), FB=256, num_warps=4)
    x = h16 if h16 is not None else h32
    act = torch.empty(P, FF, device=dev, dtype=torch.bfloat16)
    bnu = 32 if MAXB * (FF // 64) < 256 else 64       # few expert blocks (batch 1-8): narrower tiles, more CTAs in flight
    w8 = FP8 and getattr(m, '_w13_q', None) is not None
    _k_moe_up[(MAXB * (FF // bnu),)](x, m._w13_q if w8 else m.w13, srt, bexp, nb, act, P, x.stride(0), m._w13_s if w8 else wt,
                                     D=D, F=FF, K=K, BM=BM, BN=bnu, BK=64, X32=h16 is None, W8=w8, num_warps=4, num_stages=4)
    out = torch.empty(P, D, device=dev, dtype=torch.bfloat16)
    bnd = 32 if MAXB * (D // 64) < 256 else 64
    _k_moe_down[(MAXB * (D // bnd),)](act, m._w2_q if w8 else m.w2, srt, bexp, nb, out, P, m._w2_s if w8 else wt, D=D, F=FF,
                                      BM=BM, BN=bnd, BK=64, W8=w8, num_warps=4, num_stages=4)
    return out, wt


# expert tiles for the Triton grouped path (prefill): BM rows of one expert, BN output columns, BK depth
# tiles from the sweep on the RTX PRO 6000 (tools/fastmoe/bench_grouped.py, 2026-11-14): 4.48 ms per MoE layer at 16,384
# tokens vs 5.76 ms for torch._grouped_mm; other GPUs may prefer other tiles (EPODE_TGROUPED_CFG='{"BM": 128, ...}')
TGROUPED_CFG = dict(BM=64, BNU=128, BND=128, BK=32, WU=8, WD=8, SU=3, SD=3)
TGROUPED_CFG.update(__import__('json').loads(os.environ.get('EPODE_TGROUPED_CFG', '{}')))   # tile sweeps: tools/fastmoe/bench_grouped.py


def _moe_grouped_triton(m, h32, h16, cfg=None):
    """Routed experts for many tokens (prefill) as two Triton grouped GEMMs over expert-sorted row blocks: rows are gathered
    inside the GEMM, SwiGLU in its epilogue, outputs written per (token, choice) row. The block table is built with torch
    ops on the GPU (no host sync). Returns (out (T*K, d) bf16, weights (T, K) fp32), like _moe_routed."""
    g = dict(TGROUPED_CFG, **(cfg or {}))
    c = m.c
    T, D, FF, E, K = h32.size(0), c.d, c.exp_ff, c.n_exp, c.moe_top_k
    dev, BM = h32.device, g['BM']
    idx = torch.empty(T, K, device=dev, dtype=torch.int32)
    wt = torch.empty(T, K, device=dev, dtype=torch.float32)
    _k_route[(T,)](F.linear(h32, m.router), m.bias, idx, wt, E=E, EP=_np2(E + 1), K=K, num_warps=1)
    flat = idx.reshape(-1).long()
    P = flat.numel()
    counts = torch.zeros(E, device=dev, dtype=torch.long).index_add_(0, flat, torch.ones_like(flat))
    padded = (counts + BM - 1) // BM * BM
    pend = torch.cumsum(padded, 0)
    order = torch.argsort(flat, stable=True)
    es = flat[order]
    dest = (pend - padded)[es] + torch.arange(P, device=dev) - (torch.cumsum(counts, 0) - counts)[es]
    MAXB = triton.cdiv(P, BM) + E
    srt = torch.full((MAXB * BM,), P, device=dev, dtype=torch.int32)
    srt[dest] = order.to(torch.int32)
    nb = (pend[-1:] // BM).to(torch.int32)
    bexp = torch.searchsorted(pend, torch.arange(MAXB, device=dev) * BM, right=True).to(torch.int32)
    act = torch.empty(P, FF, device=dev, dtype=torch.bfloat16)
    w8 = FP8 and FP8_PREFILL and getattr(m, '_w13_q', None) is not None
    _k_moe_up[(MAXB * (FF // g['BNU']),)](h16, m._w13_q if w8 else m.w13, srt, bexp, nb, act, P, h16.stride(0),
                                           m._w13_s if w8 else wt, D=D, F=FF, K=K, BM=BM, BN=g['BNU'], BK=g['BK'], X32=False,
                                           W8=w8, num_warps=g['WU'], num_stages=g['SU'])
    out = torch.empty(P, D, device=dev, dtype=torch.bfloat16)
    _k_moe_down[(MAXB * (D // g['BND']),)](act, m._w2_q if w8 else m.w2, srt, bexp, nb, out, P, m._w2_s if w8 else wt, D=D,
                                            F=FF, BM=BM, BN=g['BND'], BK=g['BK'], W8=w8, num_warps=g['WD'], num_stages=g['SD'])
    return out, wt


def _lin(x, weight, q8=None):
    """bf16 x (..., K) @ weight^T; with q8 = (float8 e4m3 weight, fp32 per-row scale) from _fp8_quant the Triton W8A16
    kernel reads the FP8 copy (half the bytes), else F.linear."""
    if q8 is None or not FP8 or (x.numel() // x.size(-1) > 64 and not FP8_PREFILL):   # flags read per call (checks)
        return F.linear(x, weight)
    wq, sc = q8
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    M, N, K = x2.size(0), wq.size(0), wq.size(1)
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    if M <= 64:                                          # decode: GEMV-like, many narrow column tiles
        BM, BN, BK, nw, ns = 16, 32, 128, 4, 4
    else:
        BM, BN, BK, nw, ns = 64, 128, 64, 8, 3
    _k_lin8[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x2, wq, sc, y, M, N, x2.stride(0), K=K, BM=BM, BN=BN, BK=BK,
                                                      num_warps=nw, num_stages=ns)
    return y.view(*shp[:-1], N)


def _fp8_quant(w):
    """float8 e4m3 copy of a (..., N, K) weight with one fp32 scale per output row (amax / 448)."""
    a = w.float().abs().amax(-1).clamp(min=1e-12)
    sc = (a / 448.0).contiguous()
    return (w.float() / sc[..., None]).to(torch.float8_e4m3fn).contiguous(), sc


def _mlp_fused(mlp, h16):
    """MLP.forward for bf16 input: two GEMMs and one SwiGLU kernel; returns bf16."""
    y = _lin(h16, mlp.w13.weight, getattr(mlp, '_q13', None))
    f = y.size(-1) // 2
    act = torch.empty(y.size(0), f, device=y.device, dtype=torch.bfloat16)
    _k_silu_mul[(y.size(0), triton.cdiv(f, 512))](y, act, F=f, BF=512)
    return _lin(act, mlp.w2.weight, getattr(mlp, '_q2', None))


class MoE(nn.Module):
    def _experts_dense(s, xb, idx, w):                 # xb (T, d) bf16; idx, w (T, k): chosen experts and their weights
        gate = torch.zeros(xb.size(0), s.c.n_exp, device=xb.device, dtype=torch.float32).scatter_(1, idx, w)
        a, b = torch.matmul(xb.unsqueeze(0), s.w13.transpose(1, 2)).chunk(2, -1)       # (E, T, ff) each
        y = torch.bmm(F.silu(a) * b, s.w2.transpose(1, 2))                             # (E, T, d) bf16, as the loop
        return torch.einsum('etd,te->td', y.float(), gate)

    def _experts_bmm(s, xs, es):                       # xs (N, d) grouped by expert, es (N,) sorted expert ids
        E, N = s.c.n_exp, xs.size(0)
        counts = torch.bincount(es, minlength=E)
        rank = torch.arange(N, device=xs.device) - (torch.cumsum(counts, 0) - counts)[es]
        cap = int(counts.max())                        # the layer's only host sync
        xp = xs.new_zeros(E, cap, xs.size(1), dtype=s.w13.dtype)
        xp[es, rank] = xs.to(s.w13.dtype)
        a, b = torch.bmm(xp, s.w13.transpose(1, 2)).chunk(2, -1)
        return torch.bmm(F.silu(a) * b, s.w2.transpose(1, 2))[es, rank].float()

    def __init__(s, c):
        super().__init__()
        s.c = c
        s.router = nn.Parameter(torch.empty(c.n_exp, c.d))
        s.w13 = nn.Parameter(torch.empty(c.n_exp, 2 * c.exp_ff, c.d))
        s.w2 = nn.Parameter(torch.empty(c.n_exp, c.d, c.exp_ff))
        s.shared = MLP(c.d, c.shared_ff)
        s.register_buffer('bias', torch.zeros(c.n_exp, dtype=torch.float32), persistent=True)   # fp32 even under a bf16 default

    def fused_tail(s, h32, h16, xn, nw, h16n):
        """FUSED_PREFILL block tail, in place: xn += routed experts + shared expert of the normed input (h32 fp32, h16 bf16),
        then h16n = bf16(RMSNorm with weight nw of xn), the next layer's input (or the final norm)."""
        c, T = s.c, h32.size(0)
        inv = None
        if MOE_FUSED and T <= MOE_DENSE_MAX:
            out, wt = _moe_routed(s, h32, h16)
        elif MOE_TGROUPED or (FP8 and FP8_PREFILL and getattr(s, '_w13_q', None) is not None):
            out, wt = _moe_grouped_triton(s, h32, h16)
        else:
            out, wt, inv = s._grouped_mm_sorted(h32, h16)
        sh = _mlp_fused(s.shared, h16)
        _k_combine[(T,)](out, wt, sh, xn, nw, xn, h16n, xn, inv if inv is not None else wt, _EPS, D=c.d, K=c.moe_top_k,
                         RESID=True, HAS_INV=inv is not None)

    def _grouped_mm_sorted(s, x, h16):
        """torch routing + torch._grouped_mm experts with the Triton SwiGLU; returns (out in expert order, weights (T, K),
        inv = row of pair t*K + j in out)."""
        c = s.c
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
        idx = torch.topk(scores + s.bias.float(), c.moe_top_k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        flat = idx.reshape(-1)
        tok = torch.arange(x.size(0), device=x.device).repeat_interleave(c.moe_top_k)
        order = torch.argsort(flat, stable=True)
        xs = h16[tok[order]]
        offs = torch.cumsum(torch.bincount(flat, minlength=c.n_exp), 0, dtype=torch.int32)
        g13 = torch._grouped_mm(xs, s.w13.transpose(-2, -1), offs=offs)
        f = g13.size(-1) // 2
        act = torch.empty(g13.size(0), f, device=x.device, dtype=g13.dtype)
        _k_silu_mul[(g13.size(0), triton.cdiv(f, 512))](g13, act, F=f, BF=512)
        out = torch._grouped_mm(act, s.w2.transpose(-2, -1), offs=offs)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        return out, w.contiguous(), inv

    def forward(s, x, h16=None):
        """x: normed input (fp32, router input); h16: the same in bf16 when the caller has it (saves the casts)."""
        c, shp = s.c, x.shape
        x = x.reshape(-1, shp[-1])
        if h16 is not None:
            h16 = h16.reshape(-1, shp[-1])
        if MOE_FUSED and x.is_cuda and x.size(0) <= MOE_DENSE_MAX:      # few tokens: only the chosen experts (Triton)
            x32 = x.float().contiguous()
            h16 = x32.to(s.w13.dtype) if h16 is None else h16
            out, wt = _moe_routed(s, x32, h16)
            sh = _mlp_fused(s.shared, h16)
            y = torch.empty_like(x32)
            _k_combine[(x32.size(0),)](out, wt, sh, y, y, y, y, y, wt, _EPS, D=c.d, K=c.moe_top_k, RESID=False, HAS_INV=False)
            return y.view(shp)
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
        idx = torch.topk(scores + s.bias.float(), c.moe_top_k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        if x.size(0) <= MOE_DENSE_MAX:
            return (s._experts_dense(x.to(s.w13.dtype), idx, w) + s.shared(x).float()).view(shp)
        flat = idx.reshape(-1); wf = w.reshape(-1)
        tok = torch.arange(x.size(0), device=x.device).repeat_interleave(c.moe_top_k)
        order = torch.argsort(flat, stable=True)                  # (token, expert) pairs grouped by expert
        ts, ws = tok[order], wf[order]
        xs = (x.to(s.w13.dtype) if h16 is None else h16)[ts]         # bf16 before the gather: the GEMMs cast to bf16 anyway
        if MOE_GROUPED and x.is_cuda:                              # every size: two grouped GEMMs, offsets stay on the GPU
            offs = torch.cumsum(torch.bincount(flat, minlength=c.n_exp), 0, dtype=torch.int32)
            g13 = torch._grouped_mm(xs, s.w13.transpose(-2, -1), offs=offs)
            if FUSED_PREFILL and triton is not None:               # SwiGLU kernel; weighted sum of each token's rows + shared
                f = g13.size(-1) // 2                               # by gather (no fp32 copies, no atomic scatter)
                act = torch.empty(g13.size(0), f, device=x.device, dtype=g13.dtype)
                _k_silu_mul[(g13.size(0), triton.cdiv(f, 512))](g13, act, F=f, BF=512)
                out = torch._grouped_mm(act, s.w2.transpose(-2, -1), offs=offs)
                inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
                sh = _mlp_fused(s.shared, h16 if h16 is not None else x.to(s.w13.dtype))
                y = torch.empty(x.size(0), shp[-1], device=x.device, dtype=torch.float32)
                _k_combine[(x.size(0),)](out, w.contiguous(), sh, y, y, y, y, y, inv, _EPS, D=shp[-1], K=c.moe_top_k,
                                         RESID=False, HAS_INV=True)
                return y.view(shp)
            a, b = g13.chunk(2, -1)
            out = torch._grouped_mm(F.silu(a) * b, s.w2.transpose(-2, -1), offs=offs).float()
        elif flat.numel() <= MOE_BMM_MAX:                            # decode / short inputs: all experts in two bmm calls
            out = s._experts_bmm(xs, flat[order])
        else:                                                      # long prefill: one GEMM per expert (big GEMMs anyway)
            counts = torch.bincount(flat, minlength=c.n_exp).tolist() # the layer's only host sync
            out = torch.empty(xs.size(0), shp[-1], device=x.device, dtype=torch.float32); o = 0
            for e, n in enumerate(counts):
                if n:
                    a, b = lin(xs[o:o + n], s.w13[e]).chunk(2, -1)
                    out[o:o + n] = lin(F.silu(a) * b, s.w2[e]).float(); o += n
        y = torch.zeros_like(x, dtype=torch.float32).index_add_(0, ts, out * ws[:, None])
        y = y + (s.shared(x) if h16 is None else _mlp_fused(s.shared, h16)).float()
        return y.view(shp)


class Block(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.n1, s.n2 = RMSNorm(c.d), RMSNorm(c.d)
        s.attn = Attn(c, layer)
        s.is_moe = layer >= c.n_dense
        s.ffn = MoE(c) if s.is_moe else MLP(c.d, c.dense_ff)
        s.is_global = (layer % c.global_every == c.global_every - 1) or layer == c.n_layer - 1
        s.attn.is_global = s.is_global

    def forward(s, x, pos, inv, mask, v1, cache):
        if FUSED_PREFILL and x.is_cuda:
            return s._forward_fused(x, pos, inv, mask, v1, cache)
        a, v1 = s.attn(s.n1(x), pos, inv, mask, v1, cache)
        x = x + a
        return x + s.ffn(s.n2(x)), v1

    def forward_handoff(s, xf, h16, nw, pos, inv, mask, v1, cache, shp):
        """FUSED_PREFILL layer on the flat fp32 residual xf (N, d) with h16 = bf16(n1(xf)) from the previous layer: returns
        (x, v1, h16 of the next layer's n1 / the final norm with weight nw). Residual adds and RMSNorms run inside _k_rms /
        _k_combine, one pass each."""
        N, D = xf.shape
        a, v1 = s.attn(h16.view(shp), pos, inv, mask, v1, cache)
        xn = torch.empty_like(xf)
        h32 = torch.empty_like(xf) if s.is_moe else xn
        hb = torch.empty_like(h16)
        _k_rms[(N,)](xf, a.reshape(N, D), s.n2.weight, xn, h32, hb, _EPS, D=D, HAS_A=True, OUT32=s.is_moe, OUT16=True)
        hn = torch.empty_like(h16)
        if s.is_moe:
            s.ffn.fused_tail(h32, hb, xn, nw, hn)
        else:
            _k_rms[(N,)](xn, _mlp_fused(s.ffn, hb), nw, xn, xn, hn, _EPS, D=D, HAS_A=True, OUT32=False, OUT16=True)
        return xn, v1, hn

    def _forward_fused(s, x, pos, inv, mask, v1, cache):
        """forward() with each RMSNorm (and the residual add before n2) as one kernel; the FFN gets bf16 and fp32 inputs."""
        shp = x.shape
        D = shp[-1]
        xf = x.reshape(-1, D).contiguous()
        N = xf.size(0)
        h16 = torch.empty(N, D, device=x.device, dtype=s.attn.wo.weight.dtype)
        _k_rms[(N,)](xf, xf, s.n1.weight, xf, xf, h16, _EPS, D=D, HAS_A=False, OUT32=False, OUT16=True)
        a, v1 = s.attn(h16.view(shp), pos, inv, mask, v1, cache)
        xn = torch.empty_like(xf)
        h32 = torch.empty_like(xf) if s.is_moe else xn
        _k_rms[(N,)](xf, a.reshape(N, D), s.n2.weight, xn, h32, h16, _EPS, D=D, HAS_A=True, OUT32=s.is_moe, OUT16=True)
        y = s.ffn(h32, h16) if s.is_moe else _mlp_fused(s.ffn, h16)
        return xn.add_(y.reshape(N, D)).view(shp), v1

    def static_step(s, x, pos, inv, mask, v1, kb, vb, wpos, Lb):
        a, v1 = s.attn.static_step(s.n1(x), pos, inv, mask, v1, kb, vb, wpos, Lb)
        x = x + a
        return x + s.ffn(s.n2(x)), v1


def _torch_paths_only():
    """Plain torch prefill / decode / experts (same math and dtypes), for hidden sizes the Triton kernels do not tile."""
    global MOE_FUSED, FUSED_STEP, FUSED_PREFILL, FAST_GEN
    MOE_FUSED = FUSED_STEP = FUSED_PREFILL = FAST_GEN = False


class EpodeForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = EpodeConfig
    _no_split_modules = ['Block']
    _supports_cache_class = True
    _tied_weights_keys = ['head.weight']
    _keep_in_fp32_modules_strict = ['norm', 'n1', 'n2', 'qn', 'kn', 'router', 'lam']   # parameter-name components

    def __init__(s, config):
        super().__init__(config)
        c = config
        s.emb = nn.Embedding(c.vocab_size, c.d)
        s.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layer)])
        s.norm = RMSNorm(c.d)
        s.head = nn.Linear(c.d, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            s.head.weight = s.emb.weight
        if any(n & (n - 1) for n in (c.d, c.exp_ff, c.shared_ff)):   # Triton kernels: verified for power-of-two
            # d / expert / shared widths only (the 7B); Note (192 / 768), Verse, Canto use the torch paths
            _torch_paths_only()
        s.post_init()

    def get_input_embeddings(s):
        return s.emb

    def get_output_embeddings(s):
        return s.head

    def _init_weights(s, m):
        pass                                    # weights always come from a checkpoint

    def _masks(s, attn_2d, B, T, past, device):
        """Boolean SDPA masks (B, 1, T, past+T): causal + padding, and the same with the sliding window."""
        S = past + T
        qp = torch.arange(past, S, device=device)[:, None]; kp = torch.arange(S, device=device)[None, :]
        causal = kp <= qp
        local = causal & (qp - kp < s.config.window)
        pad = attn_2d[:, None, None, :S].bool() if attn_2d is not None else torch.ones(B, 1, 1, S, dtype=torch.bool, device=device)
        g, l = causal[None, None] & pad, local[None, None] & pad
        # a fully masked row (left padding) would give NaN: let it see itself
        diag = (kp == qp)[None, None]
        return g | (diag & ~g.any(-1, keepdim=True)), l | (diag & ~l.any(-1, keepdim=True))

    def forward(s, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, use_cache=None,
                labels=None, cache_position=None, logits_to_keep=0, **kw):
        c = s.config
        B, T = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, past:past + T]
            else:
                position_ids = torch.arange(past, past + T, device=input_ids.device)[None].expand(B, T)
        if FUSED_PREFILL and FUSED_ATTN and input_ids.is_cuda:              # band-limited flash attention, no dense masks
            mg = ml = _FlashMask(attention_mask, past + T)
        else:
            mg, ml = s._masks(attention_mask, B, T, past, input_ids.device)
        inv = _rope(c, c.rope_theta, input_ids.device)
        inv_g = _rope(c, c.rope_theta_global or c.rope_theta, input_ids.device)
        x = s.emb(input_ids).float() * ((c.emb_scale or c.d ** .5))
        v1 = None
        if FUSED_PREFILL and x.is_cuda:                   # residual + RMSNorm handed from layer to layer (one pass each)
            s._fp8_prepare()
            xf = x.reshape(B * T, c.d)
            h16 = torch.empty(B * T, c.d, device=x.device, dtype=s.head.weight.dtype)
            _k_rms[(B * T,)](xf, xf, s.blocks[0].n1.weight, xf, xf, h16, _EPS, D=c.d, HAS_A=False, OUT32=False, OUT16=True)
            for i, b in enumerate(s.blocks):
                nw = s.blocks[i + 1].n1.weight if i + 1 < len(s.blocks) else s.norm.weight
                xf, v1, h16 = b.forward_handoff(xf, h16, nw, position_ids, inv_g if b.is_global else inv,
                                                mg if b.is_global else ml, v1, past_key_values if use_cache else None, (B, T, c.d))
            x = h16.view(B, T, c.d)                       # bf16(final norm(x)): what lin() feeds the head
        else:
            for b in s.blocks:
                x, v1 = b(x, position_ids, inv_g if b.is_global else inv, mg if b.is_global else ml, v1, past_key_values if use_cache else None)
            x = s.norm(x)
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        z = lin(x, s.head.weight)
        if FUSED_PREFILL and z.is_cuda:
            logits = torch.empty(z.shape, device=z.device, dtype=torch.float32)
            _k_softcap[(triton.cdiv(z.numel(), 4096),)](z, logits, float(c.softcap), z.numel(), BLOCK=4096)
        else:
            logits = c.softcap * torch.tanh(z.float() / c.softcap)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values if use_cache else None)


    def _graph_step(s, st, Lb):
        """One greedy decode step on the static state st (all device tensors), written so that it can be captured."""
        c = s.config
        kp = torch.arange(Lb, device=st['tok'].device)[None]
        valid = (kp >= st['pad'][:, None]) & (kp <= st['wpos'])
        mg = valid[:, None, None]; ml = (valid & (st['wpos'] - kp < c.window))[:, None, None]
        inv = _rope(c, c.rope_theta, kp.device); inv_g = _rope(c, c.rope_theta_global or c.rope_theta, kp.device)
        x = s.emb(st['tok']).float() * ((c.emb_scale or c.d ** .5))
        v1 = None
        for i, b in enumerate(s.blocks):
            x, v1 = b.static_step(x, st['pos'], inv_g if b.is_global else inv, mg if b.is_global else ml, v1,
                                  st['k'][i], st['v'][i], st['wpos'], Lb)
        x = s.norm(x)
        logits = lin(x, s.head.weight).float()
        logits = c.softcap * torch.tanh(logits / c.softcap)
        if 'logits' in st:                                                 # parity checks only
            st['logits'].copy_(logits[:, -1])
        nxt = logits[:, -1].argmax(-1)
        st['out'].copy_(nxt); st['tok'].copy_(nxt[:, None]); st['pos'].add_(1); st['wpos'].add_(1)
        st['gen'].index_copy_(1, st['stepi'], nxt[:, None]); st['stepi'].add_(1)

    def _fused_prepare(s):
        """Once per model: each layer's [q; gate] and [k; v] weights become two views of one (5120, d) tensor, so the decoder
        runs one GEMM for all four (no extra memory; state_dict and the other paths see the same weights)."""
        if getattr(s, '_fused_ready', False):
            return
        for b in s.blocks:
            a = b.attn
            nq = a.wqg.weight.size(0)
            w = torch.cat([a.wqg.weight.data, a.wkv.weight.data], 0)
            a.wqg.weight.data, a.wkv.weight.data = w[:nq], w[nq:]
            a._wqkv = w
        s._fused_ready = True

    def _fp8_prepare(s):
        """Once per model with EPODE_FP8=1: float8 e4m3 copies (per output row scales) of every projection, expert and MLP
        weight, read by the fused paths through _lin / the expert kernels. The bf16 weights stay (other paths, checks)."""
        if not FP8 or getattr(s, '_fp8_ready', False):
            return
        s._fused_prepare()
        with torch.no_grad():
            for b in s.blocks:
                a = b.attn
                nq = a.wqg.weight.size(0)
                q, sc = _fp8_quant(a._wqkv)
                a._qkv8, a._qg8, a._kv8 = (q, sc), (q[:nq], sc[:nq]), (q[nq:], sc[nq:])
                a._wo8 = _fp8_quant(a.wo.weight)
                f = b.ffn
                if b.is_moe:
                    f._w13_q, f._w13_s = _fp8_quant(f.w13)
                    f._w2_q, f._w2_s = _fp8_quant(f.w2)
                    f.shared._q13, f.shared._q2 = _fp8_quant(f.shared.w13.weight), _fp8_quant(f.shared.w2.weight)
                else:
                    f._q13, f._q2 = _fp8_quant(f.w13.weight), _fp8_quant(f.w2.weight)
        s._fp8_ready = True

    def _fused_step(s, st):
        """_graph_step with the Triton kernels: one new token per sequence over the static KV buffers st['k'][i], st['v'][i]
        (B, n_kv, L, D); attention reads slots [pad, wpos] (local layers: the last `window`), so one graph serves every
        position. Same state updates as _graph_step."""
        c = s.config
        B, D, HQ, HK, HD = st['tok'].size(0), c.d, c.n_head, c.n_kv, c.head_dim
        dev, NS = st['tok'].device, st['ns']
        s_w = 1 if st['wpos'].numel() > 1 else 0            # serving engine: one write slot per row (serve_epode.py)
        x = torch.empty(B, D, device=dev, dtype=torch.float32)
        h16 = torch.empty(B, D, device=dev, dtype=torch.bfloat16)
        h32 = torch.empty(B, D, device=dev, dtype=torch.float32)
        _k_embed_rms[(B,)](st['tok'], s.emb.weight, s.blocks[0].n1.weight, x, h16, float((c.emb_scale or c.d ** .5)), _EPS, D=D)
        nb_ = len(s.blocks)
        for i, b in enumerate(s.blocks):
            a = b.attn
            kc, vc = st['k'][i], st['v'][i]
            qkv = _lin(h16, a._wqkv, getattr(a, '_qkv8', None))
            q = torch.empty(B, HQ, HD, device=dev, dtype=torch.bfloat16)
            _k_prep[(B, HQ + 2 * HK)](qkv, a.qn.weight, a.kn.weight, st['pos'], st['inv_g'] if b.is_global else st['inv'],
                                      a.lam if a.lam is not None else a.qn.weight, st['v1'], q, kc, vc, st['wpos'],
                                      kc.stride(0), kc.stride(1), _EPS, s_w, HQ=HQ, HK=HK, HD=HD, FIRST=i == 0)
            op = torch.empty(B * HQ * NS, HD, device=dev, dtype=torch.float32)
            mp = torch.empty(B * HQ * NS, device=dev, dtype=torch.float32)
            lp = torch.empty(B * HQ * NS, device=dev, dtype=torch.float32)
            _k_attn[(B, HK, NS)](q, kc, vc, st['pad'], st['wpos'], op, mp, lp, kc.stride(0), kc.stride(1), HD ** -0.5, c.window, s_w,
                                 HK=HK, G=HQ // HK, GP=max(16, HQ // HK), HD=HD, BN=64, NS=NS, LOCAL=not b.is_global, num_warps=4)
            y = torch.empty(B, HQ * HD, device=dev, dtype=torch.bfloat16)
            _k_attn_out[(B, HQ)](op, mp, lp, qkv, y, HQ=HQ, HK=HK, HD=HD, NS=NS, NSP=max(2, _np2(NS)))
            o = _lin(y, a.wo.weight, getattr(a, '_wo8', None))
            nw = s.blocks[i + 1].n1.weight if i + 1 < nb_ else s.norm.weight
            if b.is_moe:
                _k_rms[(B,)](x, o, b.n2.weight, x, h32, h16, _EPS, D=D, HAS_A=True, OUT32=True, OUT16=True)
                side = st.get('side')
                if side is not None:                  # shared expert in parallel with routing + routed experts
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        sh = _mlp_fused(b.ffn.shared, h16)
                    out, wt = _moe_routed(b.ffn, h32, h16)
                    torch.cuda.current_stream().wait_stream(side)
                else:
                    out, wt = _moe_routed(b.ffn, h32, h16)
                    sh = _mlp_fused(b.ffn.shared, h16)
                _k_combine[(B,)](out, wt, sh, x, nw, x, h16, x, wt, _EPS, D=D, K=c.moe_top_k, RESID=True, HAS_INV=False)
            else:
                _k_rms[(B,)](x, o, b.n2.weight, x, h32, h16, _EPS, D=D, HAS_A=True, OUT32=False, OUT16=True)
                _k_rms[(B,)](x, _mlp_fused(b.ffn, h16), nw, x, h32, h16, _EPS, D=D, HAS_A=True, OUT32=False, OUT16=True)
        logits = F.linear(h16, s.head.weight)          # bf16; softcap is monotonic and keeps bf16 ties, so the argmax is the same
        if 'logits' in st:                             # parity checks only
            st['logits'].copy_(c.softcap * torch.tanh(logits.float() / c.softcap))
        nxt = logits.argmax(-1)
        st['out'].copy_(nxt); st['tok'].copy_(nxt[:, None]); st['pos'].add_(1); st['wpos'].add_(1)
        if 'wmax' in st:                               # serving engine: idle rows stay inside their KV row
            st['wpos'].clamp_(max=st['wmax'])
        if 'gen' in st:
            st['gen'].index_copy_(1, st['stepi'], nxt[:, None]); st['stepi'].add_(1)

    def _static_state(s, input_ids, am, n_new, past, first):
        """Static decode state after the prompt: KV buffers (B, n_kv, T0 + n_new, D) holding the prompt's cache, positions,
        padding, output buffer; plus what the fused step needs (RoPE frequencies, layer-0 values, KV splits)."""
        c, dev, B, T0 = s.config, input_ids.device, input_ids.size(0), input_ids.size(1)
        L = T0 + n_new
        dt = s.head.weight.dtype
        st = dict(k=[], v=[])
        for lay in past.layers:
            kb = torch.zeros(B, c.n_kv, L, c.head_dim, device=dev, dtype=dt); kb[:, :, :T0] = lay.keys
            vb = torch.zeros(B, c.n_kv, L, c.head_dim, device=dev, dtype=dt); vb[:, :, :T0] = lay.values
            st['k'].append(kb); st['v'].append(vb)
        pad = (am == 0).sum(1)
        st.update(tok=first[:, None].clone(), pos=(T0 - pad)[:, None].clone(), wpos=torch.full((1,), T0, device=dev, dtype=torch.long),
                  pad=pad, out=first.clone(), gen=torch.full((B, n_new), 0, device=dev, dtype=torch.long),
                  stepi=torch.ones(1, device=dev, dtype=torch.long))
        st['gen'][:, 0] = first
        st['inv'] = _rope(c, c.rope_theta, dev)
        st['inv_g'] = _rope(c, c.rope_theta_global or c.rope_theta, dev)
        st['v1'] = torch.empty(B, c.n_kv, c.head_dim, device=dev, dtype=dt)
        st['side'] = torch.cuda.Stream(device=dev) if (dev.type == 'cuda' and DECODE_STREAMS) else None
        # KV splits: about 256 slots each, and enough (sequence, KV head, split) programs to fill the GPU at small batch
        st['ns'] = max(1, min(triton.cdiv(L, 256) if triton is not None else 1, -(-256 // (B * c.n_kv)), 32))
        return st

    @torch.no_grad()
    def generate(s, input_ids=None, attention_mask=None, max_length=None, max_new_tokens=None, stopping_criteria=None,
                 do_sample=False, **kw):
        B = input_ids.size(0) if input_ids is not None else 0
        am = attention_mask if attention_mask is not None else (torch.ones_like(input_ids) if input_ids is not None else None)
        left = am is not None and bool((am.cummax(1).values == am).all())           # zeros only before the first one
        fused = FUSED_STEP and B <= FUSED_MAX_B
        if (not FAST_GEN or input_ids is None or not input_ids.is_cuda or do_sample or kw.get('num_beams', 1) != 1
                or kw.get('num_return_sequences', 1) != 1 or not left or kw.get('streamer') is not None
                or not (fused or B <= MOE_DENSE_MAX)):
            return super().generate(input_ids=input_ids, attention_mask=attention_mask, max_length=max_length,
                                    max_new_tokens=max_new_tokens, stopping_criteria=stopping_criteria, do_sample=do_sample, **kw)
        c, dev, T0 = s.config, input_ids.device, input_ids.size(1)
        n_new = max_new_tokens if max_new_tokens is not None else (max_length - T0 if max_length else 20)
        if n_new <= 0:
            return input_ids
        eos = kw.get('eos_token_id', c.eos_token_id); eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        pad_id = kw.get('pad_token_id', c.pad_token_id) or 0
        o = s(input_ids=input_ids, attention_mask=am, use_cache=True, logits_to_keep=1)
        first = (o.logits[:, -1]).argmax(-1)
        L = T0 + n_new
        st = s._static_state(input_ids, am, n_new, o.past_key_values, first)
        st['gen'].fill_(pad_id); st['gen'][:, 0] = first
        del o
        if fused:
            s._fused_prepare()
            s._fp8_prepare()
        # stop strings of lm-eval's MultiTokenEOSCriteria are checked on the decoded text every CHECK steps (GPU steps are
        # queued back to back in between); any other criterion is called on the token ids at the same points
        crit = list(stopping_criteria or [])
        seqs = [x.sequence for x in crit if hasattr(x, 'sequence') and hasattr(x, 'tokenizer')]
        dec = next((x.tokenizer for x in crit if hasattr(x, 'tokenizer')), None)
        other = [x for x in crit if not (hasattr(x, 'sequence') and hasattr(x, 'tokenizer'))]
        CHECK = 8
        graphs, pool, Lb, g, n_done = {}, torch.cuda.graph_pool_handle(), 0, None, 1

        def check(n):
            gen = st['gen'][:, :n].cpu()
            hit_eos = torch.zeros(B, dtype=torch.bool)
            for e in eos:
                hit_eos |= (gen == e).any(1)
            done = hit_eos.clone()
            if seqs and dec is not None:
                texts = dec.batch_decode(gen)
                done |= torch.tensor([any(q in t for q in seqs) for t in texts])
            if other:
                ids_ = torch.cat([input_ids.cpu(), gen], 1)
                done |= torch.as_tensor(other[0](ids_, None)).bool().expand(B) if len(other) == 1 else torch.as_tensor(
                    torch.stack([torch.as_tensor(o_(ids_, None)).bool().expand(B) for o_ in other]).any(0))
            return gen, bool(done.all())

        gen, stop = check(1)
        while not stop and n_done < n_new:
            for _ in range(min(CHECK, n_new - n_done)):
                w = T0 + n_done - 1                                        # position written by this step
                if (g is None) if fused else (w + 1 > Lb):
                    Lb = L if fused else min(L, ((w + 1 + 255) // 256) * 256)
                    step = s._fused_step if fused else (lambda st_, Lb_=Lb: s._graph_step(st_, Lb_))
                    snap = {k: st[k].clone() for k in ('tok', 'pos', 'wpos', 'out', 'stepi')}
                    side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        step(st)                                           # warm-up (its writes are redone below)
                    torch.cuda.current_stream().wait_stream(side)
                    for k, v in snap.items():
                        st[k].copy_(v)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        step(st)
                    graphs[Lb] = g
                g.replay(); n_done += 1
            gen, stop = check(n_done)
        del graphs, st
        out = gen.clone()
        for i in range(B):                                                 # like transformers: pad after a row's eos
            hits = [j for j in range(out.size(1)) if int(out[i, j]) in eos]
            if hits:
                out[i, hits[0] + 1:] = pad_id
        return torch.cat([input_ids.cpu(), out], 1).to(dev)


EpodeConfig.register_for_auto_class()
EpodeForCausalLM.register_for_auto_class('AutoModelForCausalLM')
