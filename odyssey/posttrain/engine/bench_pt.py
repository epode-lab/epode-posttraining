#!/usr/bin/env python3
"""bench_pt.py CKPT B T ACCUM STEPS [GROUPS]: training throughput of PTEngine + AdamW on the trained subset (tokens/s incl. optimizer, peak memory)."""
import os, sys, time, json, numpy as np, torch
for k in ("EPODE_MOE_GROUPED", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_FAST_GEN"): os.environ[k] = "0"
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flag_eval_build import build
from pt_engine import PTEngine
from pt_opt import CompactAdamW
ck, B, T, A, S = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); train = tuple((sys.argv[6] if len(sys.argv) > 6 else "attn,norm,shared,dense,emb").split(","))
m = build(ck, "/opt/flag_eval/full_C.json"); m.train()
rows = np.fromfile("/opt/h200_run/rl/rows_r4/rows.u16", dtype=np.uint16).astype(np.int64)
def batch(i):
    o = (i * B * T) % (len(rows) - B * T - 1); x = torch.from_numpy(rows[o:o + B * T]).view(B, T).cuda(); x[:, 0] = 0; return x
eng = PTEngine(m, train); eng.reorder_experts(batch(0)[:min(B, 8)])
opt = CompactAdamW(m, lr=1e-6, named=eng.named)
torch.cuda.synchronize(); print(f"trained {eng.n_train/1e9:.2f}B params; on GPU after optimizer init {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
torch.cuda.reset_peak_memory_stats(); log = []; k = 1
for st in range(S + 1):
    torch.cuda.synchronize(); t0 = time.time(); ls = 0.0
    for a in range(A): ls += eng.step(batch(k), None, B * (T - 1) * A)[0]; k += 1
    torch.cuda.synchronize(); t1 = time.time(); gn = opt.step(clip=1.0); torch.cuda.synchronize(); t2 = time.time()
    log.append((t1 - t0, t2 - t1)); print(f"step {st}: loss {ls:.4f} grad norm {gn:.3f} | micro-batches {t1 - t0:.2f} s, optimizer {t2 - t1:.3f} s", flush=True)
fb = sum(x[0] for x in log[1:]) / S; op = sum(x[1] for x in log[2:]) / max(1, S - 1)
print("BENCH_PT", json.dumps(dict(B=B, T=T, accum=A, groups=",".join(train), fwd_bwd_s=round(fb, 3), opt_s=round(op, 3), tok_s=round(B * T * A / (fb + op)), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
