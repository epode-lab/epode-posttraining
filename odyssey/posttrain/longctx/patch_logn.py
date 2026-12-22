#!/usr/bin/env python3
"""patch_logn.py MODELING_FILE: adds the optional length-aware query scaling of the global attention layers to an Epode modeling file.

config.global_logn_base = B > 1: in every global layer the query at position p (0-based, inside its own sequence) is multiplied, after q-norm
and RoPE, by max(1, ln(p + 1) / ln(B)). Up to position B - 1 the factor is exactly 1, so nothing changes inside the trained length; beyond it
the attention gets sharper as more keys compete (q and k are RMS-normalised, so without it the logit range is fixed while the number of keys
grows). Default (attribute missing or 0): the model is unchanged. Covers the four inference paths: plain forward, fused prefill, plain one-token
step and fused one-token step. Every anchor must match exactly; the original file is kept as FILE.orig_before_logn."""
import os, sys
p = sys.argv[1]; s = open(p).read()
if "_logn_scale" in s: print("already patched:", p); sys.exit(0)


def rep(s, old, new, count):
    assert s.count(old) == count, f"anchor found {s.count(old)} times, expected {count}: {old[:80]!r}"
    return s.replace(old, new)


s = rep(s, "class Attn(nn.Module):\n", '''def _logn_scale(c, pos):
    """Global layers with config.global_logn_base = B > 1: factor max(1, ln(pos + 1) / ln(B)) for the query at 0-based position pos."""
    import math
    return torch.clamp(torch.log(pos.float() + 1.0) * (1.0 / math.log(float(c.global_logn_base))), min=1.0)


class Attn(nn.Module):
''', 1)
s = rep(s, "        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)\n", '''        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)
        if s.is_global and getattr(c, 'global_logn_base', 0):
            q = q * _logn_scale(c, pos)[:, :, None, None]
''', 2)
s = rep(s, "                                                      HQ=HQ, HK=HK, HD=HD, BT=BT, FIRST=first)\n", '''                                                      HQ=HQ, HK=HK, HD=HD, BT=BT, FIRST=first)
        if s.is_global and getattr(c, 'global_logn_base', 0):
            q.mul_(_logn_scale(c, pos)[:, None, :, None])
''', 1)
s = rep(s, "                                      kc.stride(0), kc.stride(1), _EPS, s_w, HQ=HQ, HK=HK, HD=HD, FIRST=i == 0)\n", '''                                      kc.stride(0), kc.stride(1), _EPS, s_w, HQ=HQ, HK=HK, HD=HD, FIRST=i == 0)
            if b.is_global and getattr(c, 'global_logn_base', 0):
                q.mul_(_logn_scale(c, st['pos'])[:, :, None])
''', 1)
if not os.path.exists(p + ".orig_before_logn"): open(p + ".orig_before_logn", "w").write(open(p).read())
tmp = p + ".tmp_logn"; open(tmp, "w").write(s); compile(s, p, "exec"); os.replace(tmp, p); print("patched:", p)
