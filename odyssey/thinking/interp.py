#!/usr/bin/env python3
"""interp.py BASE_PT TUNED_PT ALPHA OUT_PT (2026-12-18): weight interpolation base + ALPHA * (tuned - base) for every tensor the
thinking SFT changed; tensors it did not change are copied from the tuned save. The two think-token embedding rows (ids 7, 8)
are taken from the tuned model unscaled (the base never trained them). Output keys follow the tuned save (HF-port names)."""
import sys, torch
B, T, A, O = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
b = torch.load(B, map_location="cpu", mmap=True, weights_only=False); b = b.get("model", b)
b = {k.replace("emb.base.", "emb."): v for k, v in b.items()}
t = torch.load(T, map_location="cpu", mmap=True, weights_only=False)["model"]
out, n = {}, 0
for k, v in t.items():
    if k in b and b[k].shape == v.shape and not torch.equal(b[k], v.to(b[k].dtype)):
        bf, tf = b[k].float(), v.float(); m = bf + A * (tf - bf)
        if k == "emb.weight": m[7:9] = tf[7:9]
        out[k] = m.to(v.dtype); n += 1
    else:
        out[k] = v
torch.save({"model": out}, O + ".tmp"); import os; os.replace(O + ".tmp", O)
print("INTERP", O, "alpha", A, "changed tensors", n, flush=True)
