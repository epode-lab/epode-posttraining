#!/usr/bin/env python3
"""verify_full.py [B T]: on the REAL 15B model, the engine's full-parameter gradient against the stock model's autograd, for a card that holds both
(B300: 288 GB). Peak memory about 30 GB weights + 30 GB autograd gradients + 30 GB engine gradients + activations.
Per group: cosine and norm ratio. The autograd gradients are moved to .ref buffers and compared tensor by tensor (no second copy of all gradients)."""
import os, sys, numpy as np, torch
for k in ("EPODE_MOE_GROUPED", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_FAST_GEN"): os.environ[k] = "0"
os.environ["EPODE_MOE_BMM_MAX"] = "1000000000"; os.environ.setdefault("EPODE_MODEL_DIR", "/opt/flag_eval/model_np2")
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flag_eval_build import build
from pt_engine import PTEngine, group_of
B, T = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2, 1024); ALL = ("attn", "norm", "shared", "dense", "emb", "router", "experts")
m = build(os.environ.get("PT_BASE", "/opt/h200_run/merges/ramp_steep_37750.pt"), "/opt/flag_eval/full_C.json"); m.train()
rows = np.fromfile(os.environ.get("PT_CALIB", "/opt/h200_run/rl/rows_r4/rows.u16"), dtype=np.uint16).astype(np.int64)
x = torch.from_numpy(rows[:B * T]).view(B, T).cuda(); x[:, 0] = 0
g = torch.Generator(device="cuda").manual_seed(1); w = (torch.rand(B, T - 1, device="cuda", generator=g) < 0.5).float(); w[:, : T // 4] = 0
for n, p in m.named_parameters(): p.requires_grad_(True)
lg = m(x).logits
nll = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1), reduction="none")
ls = (nll * w.reshape(-1)).sum() / w.sum(); ls.backward(); del lg, nll
ref = {}
for n, p in m.named_parameters(): ref[n] = p.grad; p.grad = None; p.requires_grad_(False)
torch.cuda.empty_cache()
eng = PTEngine(m, ALL); lf, nsup = eng.step(x, w)                     # no reorder: the gradients are compared in the original expert order
per = {}
for n, p in eng.named:
    a, b = ref.pop(n), p.grad; d = float((a.float() * b.float()).sum()); x1 = float(a.float().pow(2).sum()); x2 = float(b.float().pow(2).sum())
    k = group_of(n); t = per.setdefault(k, [0.0, 0.0, 0.0, 1.0]); t[0] += d; t[1] += x1; t[2] += x2; t[3] = min(t[3], d / max(1e-30, (x1 * x2) ** 0.5)); del a
print(f"VERIFY_FULL B{B} T{T}: loss stock {float(ls):.5f} engine {lf:.5f}; supervised {int(w.sum())} / {nsup}; peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
for k, (d, x1, x2, worst) in per.items(): print(f"  {k:8s} cosine {d / (x1 * x2) ** 0.5:.5f}  worst tensor {worst:.5f}  norm ratio {(x2 / x1) ** 0.5:.4f}")
tot = [sum(v[i] for v in per.values()) for i in range(3)]; print(f"  ALL      cosine {tot[0] / (tot[1] * tot[2]) ** 0.5:.5f}")
