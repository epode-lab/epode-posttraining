#!/usr/bin/env python3
"""verify_pt.py CKPT B T: PTEngine (trained subset, weighted loss, right padding) against the stock autograd path on the same batch."""
import os, sys, numpy as np, torch
for k in ("EPODE_MOE_GROUPED", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_FAST_GEN"): os.environ[k] = "0"
os.environ["EPODE_MOE_BMM_MAX"] = "1000000000"
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flag_eval_build import build
from pt_engine import PTEngine, group_of
ck, B, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); train = tuple((sys.argv[4] if len(sys.argv) > 4 else "attn,norm,shared,dense,emb").split(","))
m = build(ck, "/opt/flag_eval/full_C.json"); m.train()
rows = np.fromfile("/opt/h200_run/rl/rows_r4/rows.u16", dtype=np.uint16).astype(np.int64)
x = torch.from_numpy(rows[5000:5000 + B * T]).view(B, T).cuda(); x[:, 0] = 0
g = torch.Generator(device="cuda").manual_seed(1)
w = (torch.rand(B, T - 1, device="cuda", generator=g) < 0.5).float(); w[:, : T // 4] = 0; w[0, T // 2:] = 0; x[0, T // 2 + 1:] = 0     # prompt part unsupervised, row 0 right-padded
for n, p in m.named_parameters(): p.requires_grad_(group_of(n) in train)
lg = m(x).logits
nll = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1), reduction="none")
ls = (nll * w.reshape(-1)).sum() / w.sum(); ls.backward(); del lg
ref = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
for p in m.parameters(): p.grad = None
eng = PTEngine(m, train)
if os.environ.get("FT_REORDER") == "1": eng.reorder_experts(torch.from_numpy(rows[900000:900000 + B * T]).view(B, T).cuda())
lf, nsup = eng.step(x, w)
per = {}; dot = n1 = n2 = 0.0
for n, p in eng.named:
    a, b = ref[n].float().flatten(), p.grad.float().flatten(); d, x1, x2 = float(a @ b), float(a @ a), float(b @ b); dot += d; n1 += x1; n2 += x2
    k = group_of(n); per.setdefault(k, [0.0, 0.0, 0.0]); per[k][0] += d; per[k][1] += x1; per[k][2] += x2
print(f"VERIFY_PT B{B} T{T} train={','.join(train)} ({eng.n_train/1e9:.2f}B params, {int(w.sum())} supervised tokens, engine counted {nsup}): loss stock {float(ls):.5f} engine {lf:.5f} | grad cosine {dot / (n1 * n2) ** 0.5:.6f} norm ratio {(n2 / n1) ** 0.5:.5f} | by group " + " ".join(f"{k} {v[0] / (v[1] * v[2]) ** 0.5:.5f}" for k, v in per.items()))
print("frozen parameters with a gradient buffer:", sum(1 for n, p in m.named_parameters() if p.grad is not None and group_of(n) not in train))
