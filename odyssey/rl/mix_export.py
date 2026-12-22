#!/usr/bin/env python3
"""mix_export.py A_EXPORT B_EXPORT ALPHA OUT (H200, 2026-12-16): out = (1 - ALPHA) * A + ALPHA * B over the floating-point tensors
present in both eval exports, computed in fp32 and cast back to A's dtypes; everything else is taken from A."""
import sys, time, torch
a, b, alpha, out = sys.argv[1:5]; alpha = float(alpha); t0 = time.time()
A = torch.load(a, map_location="cpu", mmap=True, weights_only=False); B = torch.load(b, map_location="cpu", mmap=True, weights_only=False)
Bm = B["model"] if "model" in B else B; sd = {}; n = 0; miss = 0
for k, v in A["model"].items():
    if torch.is_tensor(v) and v.is_floating_point() and k in Bm and Bm[k].shape == v.shape:
        sd[k] = ((1 - alpha) * v.float() + alpha * Bm[k].float()).to(v.dtype); n += 1
    else:
        sd[k] = v; miss += int(torch.is_tensor(v) and v.is_floating_point())
o = {kk: vv for kk, vv in A.items() if kk != "model"}; o["model"] = sd; o["mix"] = dict(a=a, b=b, alpha=alpha)
torch.save(o, out); print(f"MIX_DONE {out}: {n} tensors mixed, {miss} float tensors left from A, alpha {alpha}, {time.time() - t0:.0f} s", flush=True)
