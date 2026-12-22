#!/usr/bin/env python3
"""prof_pt.py CKPT B T [GROUPS]: device time of one PTEngine training step by kernel category (torch.profiler)."""
import os, sys, numpy as np, torch
for k in ("EPODE_MOE_GROUPED", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_FAST_GEN"): os.environ[k] = "0"
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flag_eval_build import build
from pt_engine import PTEngine
import fast_train4 as F4
from torch.profiler import profile, ProfilerActivity
ck, B, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); train = tuple((sys.argv[4] if len(sys.argv) > 4 else "attn,norm,shared,dense,emb").split(","))
m = build(ck, "/opt/flag_eval/full_C.json")
rows = np.fromfile("/opt/h200_run/rl/rows_r4/rows.u16", dtype=np.uint16).astype(np.int64)
x = torch.from_numpy(rows[:B * T]).view(B, T).cuda(); x[:, 0] = 0
eng = PTEngine(m, train); eng.reorder_experts(torch.from_numpy(rows[900000:900000 + 8 * T]).view(8, T).cuda())
import time
for _ in range(3): eng.step(x); eng.zero_grads()
torch.cuda.synchronize(); t0 = time.time(); eng.step(x); torch.cuda.synchronize(); wall = time.time() - t0; eng.zero_grads()
F4.STAT.clear(); F4.NTIER.clear()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    eng.step(x); torch.cuda.synchronize()
ka = p.key_averages()
def dt(e): return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
kern = [e for e in ka if not e.key.startswith("aten::") and dt(e) > 0 and e.cpu_time_total == 0]
def cat(k):
    l = k.lower()
    if "gemm" in l or "cutlass" in l or "xmma" in l or "matmul" in l: return "gemm"
    if "flash" in l or "attention" in l or "fmha" in l: return "attention"
    if l.startswith("triton"): return "compiled(triton)"
    if "index" in l or "gather" in l or "scatter" in l: return "index/gather/scatter"
    if "copy" in l or "cat" in l or "memcpy" in l or "memset" in l: return "copy/cat/mem"
    if "elementwise" in l: return "elementwise"
    return "other"
agg = {}
for e in kern:
    c = cat(e.key); agg.setdefault(c, [0, 0]); agg[c][0] += dt(e); agg[c][1] += e.count
kt = sum(v[0] for v in agg.values())
print(f"PROF_PT B{B} T{T}: wall {wall*1e3:.0f} ms ({B*T/wall:.0f} tok/s), kernel device time {kt/1e3:.0f} ms in {sum(v[1] for v in agg.values())} launches; expert padding {sum(F4.STAT)/len(F4.STAT):.2f}x, tiers {sum(F4.NTIER)/len(F4.NTIER):.1f}")
for c, v in sorted(agg.items(), key=lambda z: -z[1][0]): print(f"  {c:24} {v[0]/1e3:8.1f} ms {100*v[0]/kt:5.1f}%  launches {v[1]}")
for e in sorted(kern, key=lambda e: -dt(e))[:22]: print(f"    {e.key[:70]:70} {dt(e)/1e3:8.1f} ms  calls {e.count}")
