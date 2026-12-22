"""flex_patch.py (2026-12-09): FlexAttention for training the Saga HF port on A40s.
The port runs every layer as masked SDPA over the full T x T scores (the boolean mask only zeroes them), so the 3/4 of the layers that
are local (window 1024) do up to 4x the needed attention work at T = 4096, and the causal half of every global layer is computed too.
patch(model) replaces Attn.forward for cache-free calls by the same computation with flex_attention and a block mask (causal, plus the
sliding window on local layers), compiled once per padded length. Right-padded batches only (padding after the real tokens, so a causal
mask without a padding term is exact for the real positions). Everything else (projections, q/k norm, RoPE, value residual, gate, output
projection) is the original code. pad_len(T) gives the length to pad a micro-batch to (multiple of 256, so at most 16 compiled shapes)."""
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
import modeling_epode as ME

_flex = torch.compile(flex_attention, dynamic=False)
_masks = {}


def pad_len(T, mult=256):
    return ((T + mult - 1) // mult) * mult


torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
_WINDOW = [0]


def _causal(b, h, q, k):
    return k <= q


def _sliding(b, h, q, k):
    return (k <= q) & (q - k < _WINDOW[0])


def _block_mask(T, window, device):
    # 12-10: module-level mask functions (a new lambda per mask changed the code object dynamo guards on, so every padded length
    # recompiled until the cache limit and then fell back to the slow eager path)
    key = (T, window)
    if key not in _masks:
        if window: _WINDOW[0] = window
        _masks[key] = create_block_mask(_sliding if window else _causal, B=None, H=None, Q_LEN=T, KV_LEN=T, device=device)
    return _masks[key]


MIN_T = 2048   # bench_flex.py on an A40: T 4096 -> 2.11x faster than masked SDPA; T 768 -> 0.68x, so short batches keep SDPA


def _forward(s, x, pos, inv, mask, v1, cache):
    if cache is not None or x.size(1) < MIN_T:
        return s._orig_forward(x, pos, inv, mask, v1, cache)
    c, B, T = s.c, x.size(0), x.size(1)
    q, g = ME.lin(x, s.wqg.weight).split(c.n_head * c.head_dim, -1)
    k, v = ME.lin(x, s.wkv.weight).split(c.n_kv * c.head_dim, -1)
    q = ME.apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)
    k = ME.apply_rope(s.kn(k.view(B, T, c.n_kv, -1)), pos, inv)
    v = v.view(B, T, c.n_kv, -1)
    if v1 is None:
        v1 = v
    else:
        v = torch.lerp(v.float(), v1.float(), s.lam.float())
    q, k, v = (t.transpose(1, 2).to(s.wo.weight.dtype).contiguous() for t in (q, k, v))
    bm = _block_mask(T, 0 if s.is_global else c.window, x.device)
    y = _flex(q, k, v, block_mask=bm, enable_gqa=True)
    y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
    return ME.lin(y, s.wo.weight).float(), v1


def patch(model):
    n = 0
    for b in model.blocks:
        a = b.attn
        if not hasattr(a, "_orig_forward"):
            a._orig_forward = a.forward
            a.forward = _forward.__get__(a, type(a)); n += 1
    return n
