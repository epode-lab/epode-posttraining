#!/usr/bin/env python3
"""tv_merge.py BASE_EXPORT RL_CKPT CTRL_CKPT ALPHA OUT (H200, 2026-12-16): add what the RL rows taught to the merged model without
taking over the drift of continued training. RL_CKPT and CTRL_CKPT are trainer checkpoints (fp32 masters) of two runs from the same
start, same steps, same data stream; the control run has no RL rows. out = base + ALPHA * (rl - ctrl), computed in fp32 and cast to
the base export's dtypes (the difference must come from the fp32 checkpoints: bf16 exports would bury it in rounding noise).
Prints the size of the difference relative to the weights."""
import sys, time, torch
base, rlp, ctp, alpha, out = sys.argv[1:6]; alpha = float(alpha); t0 = time.time()
b = torch.load(base, map_location="cpu", mmap=True, weights_only=False); r = torch.load(rlp, map_location="cpu", mmap=True, weights_only=False)["model"]
c = torch.load(ctp, map_location="cpu", mmap=True, weights_only=False)["model"]; sd = {}; num = 0.; den = 0.; n = 0
for k, v in b["model"].items():
    if torch.is_tensor(v) and v.is_floating_point() and k in r and k in c:
        d = r[k].float() - c[k].float(); sd[k] = (v.float() + alpha * d).to(v.dtype); n += 1
        if n % 20 == 0: num += d.norm().item() ** 2; den += v.float().norm().item() ** 2
    else: sd[k] = v
o = {kk: vv for kk, vv in b.items() if kk != "model"}; o["model"] = sd; o["task_vector"] = dict(base=base, rl=rlp, ctrl=ctp, alpha=alpha)
torch.save(o, out)
print(f"TV_DONE {out}: {n} tensors, alpha {alpha}, |rl-ctrl| / |w| on a sample {(num / max(den, 1e-30)) ** 0.5:.3e}, {time.time() - t0:.0f} s", flush=True)
