#!/usr/bin/env python3
"""make_rl_start.py TRAINER_CKPT MERGED_EXPORT OUT_CKPT (H200, 2026-12-16): a trainer checkpoint whose weights are a merged model.
The inverse of export_single_eval.py: every tensor of the merged eval export (bf16 matrices, fp32 vectors / routers / balancing
biases) replaces the tensor of the same name in the trainer checkpoint's "model" dict, cast to that tensor's dtype; '.load' counters,
MTP heads, optimizer and data state stay as in the trainer checkpoint (step 33500). Prints the mean absolute change as a check."""
import sys, time, torch
src, mrg, out = sys.argv[1:4]; t0 = time.time()
c = torch.load(src, map_location="cpu", mmap=True, weights_only=False); m = torch.load(mrg, map_location="cpu", mmap=True, weights_only=False)["model"]
md = c["model"]; n = 0; miss = [k for k in m if k not in md]; tot = 0.; cnt = 0; new = {}
if miss: raise SystemExit(f"merged tensors not in the trainer checkpoint: {miss[:5]}")
for k, v in md.items():
    if torch.is_tensor(v) and k in m:
        w = m[k]
        if w.shape != v.shape: raise SystemExit(f"shape mismatch {k}: {tuple(w.shape)} vs {tuple(v.shape)}")
        if n % 40 == 0: tot += (w.float() - v.float()).abs().mean().item(); cnt += 1
        new[k] = w.to(v.dtype).contiguous(); n += 1
    else: new[k] = v
c["model"] = new; c["rl_start"] = dict(trainer_ckpt=src, merged=mrg, replaced=n)
torch.save(c, out + ".tmp"); import os; os.replace(out + ".tmp", out)
print(f"RLSTART {out}: {n} tensors replaced of {len(md)} model entries, mean |change| on a sample {tot / max(1, cnt):.3e}, keys kept {len(md) - n}, {time.time() - t0:.0f} s", flush=True)
