"""Saga 7B MoE -> ~2B dense initialisation (2026-11-28.
Target architecture: the same 24 layers / d 2048 / attention / tied 65K vocab, every FFN dense SwiGLU of width F (cfg n_dense = 24,
dense_ff = F; default F = 10240 -> 1.996B parameters). No model-code change: Saga's dense layers are this MLP.
Per MoE layer (blocks 2..23) of the teacher, on a calibration set of real tokens (general text, code, maths, chat, all
training-side data):
  1. neuron importance: every routed-expert neuron n = (expert e, unit j) contributes g_e(x) * h_n(x) * W2_e[:, j] to the layer
     output, where h_n = silu(gate) * up and g_e is the renormalised top-4 routing weight (0 when e is not chosen).
     score_n = sum_x (g_e(x) h_n(x))^2 * ||W2_e[:, j]||^2  (output energy it carries in the MoE)
  2. keep the shared expert (2048 units, always on) + the F - 2048 routed neurons with the largest score, as one dense
     SwiGLU layer whose units are always on (their w1 / w3 rows copied unchanged)
  3. refit the down-projection by ridge least squares so that the dense layer reproduces the full MoE output (routed + shared)
     on the calibration tokens: W2' = argmin sum_x || H(x) W2' - Y(x) ||^2 + lambda ||W2'||^2, H = all F unit activations.
     This absorbs the routing weights and part of the dropped neurons' contribution in closed form.
Dense blocks 0-1 keep their 6144 units; the extra F - 6144 units start with zero W2 (exact same function) and random w1 / w3.
usage: build_dense.py TEACHER.pt OUT.pt OUT_CFG.json [--ff 10240] [--rows 120] [--lam 1e-3]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('teacher'); ap.add_argument('out'); ap.add_argument('out_cfg')
ap.add_argument('--ff', type=int, default=10240); ap.add_argument('--rows', type=int, default=120); ap.add_argument('--lam', type=float, default=1e-3)
ap.add_argument('--seed', type=int, default=20261128)
a = ap.parse_args()
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
os.environ['EPODE_SAGA_CFG'] = 'kf7b65_cfg.json'
import train_chat as TC, keyframe_extreme_backend as backend
backend.configure_performance(True); backend.enable_fa4()
model, c, meta = TC.load('saga7b', a.teacher); model.eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if p.dim() >= 2 and not n.endswith('router'): p.data = p.data.to(torch.bfloat16)
moes = [(i, b.ffn) for i, b in enumerate(model.blocks) if b.is_moe]; E, K, H, D = c.n_exp, c.top_k, c.exp_ff, c.d
FR = a.ff - c.shared_ff; assert FR > 0
rng = np.random.default_rng(a.seed)
# ---------------- calibration rows: KD pack (text + chat) and the Coder pack (maths / code chat) ----------------
def take(d, n):
    P = TC.Packed(d, c.seq); idx = np.sort(rng.choice(P.n, size=min(n, P.n), replace=False))
    return [(np.asarray(P.rows[i], dtype=np.int64), np.asarray(P.mask[i], dtype=np.bool_)) for i in idx]
rows = take('/dev/shm/kdpack', int(a.rows * 0.75)) + take('/opt/saga_chat/data/pack_coder4', a.rows - int(a.rows * 0.75))
print('CALIB rows', len(rows), 'tokens', len(rows) * c.seq, flush=True)


def fwd(ids):
    x = torch.from_numpy(ids[None, :-1]).cuda(); T = x.size(1)
    st = np.unique(np.concatenate(([0], TC.doc_starts(ids[:-1], 0), [T]))).astype(np.int32)
    cu = torch.from_numpy(st).cuda(); mx = int(np.diff(st).max())
    mk = (backend.VarlenMask(cu, mx, c.window), backend.VarlenMask(cu, mx, 0))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        model.hidden(x, mk)


def routing(mod, x):
    sc = torch.sigmoid(F.linear(x.float(), mod.router.float()))
    idx = torch.topk(sc + mod.bias.float(), K, dim=-1).indices
    w = sc.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
    g = torch.zeros(x.size(0), E, device=x.device).scatter_(1, idx, w)
    return g                                                     # (N, E) routing weight per expert


# ---------------- pass 1: neuron output energy in the MoE ----------------
score = {k: torch.zeros(E, H, dtype=torch.float64, device='cuda') for k in range(len(moes))}
w2n = {k: m.w2.float().norm(dim=1) ** 2 for k, (_, m) in enumerate(moes)}   # (E, H): ||W2_e[:, j]||^2  (w2 is (E, d, h))
def hook1(k):
    def f(mod, inp, out):
        x = inp[0].reshape(-1, D); g = routing(mod, x); xb = x.to(torch.bfloat16)
        for e in range(E):
            sel = g[:, e] > 0
            if not sel.any(): continue
            h = F.linear(xb[sel], mod.w13[e]); u, v = h.chunk(2, -1); act = (F.silu(u) * v).float() * g[sel, e:e + 1]
            score[k][e] += (act ** 2).sum(0).double()
    return f
t0 = time.time(); hs = [m.register_forward_hook(hook1(k)) for k, (_, m) in enumerate(moes)]
with torch.no_grad():
    for ids, _ in rows: fwd(ids)
for h in hs: h.remove()
keep = {}
for k in range(len(moes)):
    s = (score[k] * w2n[k].double()).flatten()
    top = torch.topk(s, FR).indices.sort().values
    keep[k] = (top // H, top % H)                                # (expert ids, unit ids)
    cover = s[top].sum().item() / s.sum().item()
    print('SELECT block', moes[k][0], 'kept energy share', round(cover, 4), 'experts touched', int(keep[k][0].unique().numel()), round(time.time() - t0), 's', flush=True)
# ---------------- pass 2: ridge refit of W2' on H (all F dense units) -> Y (full MoE output) ----------------
G = {k: torch.zeros(a.ff, a.ff, dtype=torch.float32, device='cuda') for k in range(len(moes))}
B = {k: torch.zeros(a.ff, D, dtype=torch.float32, device='cuda') for k in range(len(moes))}
W13 = {}
for k, (_, m) in enumerate(moes):
    ex, un = keep[k]
    gate = m.w13[ex, un]; up = m.w13[ex, H + un]                  # (FR, d) each
    sg, su = m.shared.w13.weight.chunk(2, 0)                      # (2048, d) each
    W13[k] = torch.cat([torch.cat([sg, gate]), torch.cat([su, up])]).to(torch.bfloat16)   # (2F, d): [w1; w3]
def hook2(k):
    def f(mod, inp, out):
        x = inp[0].reshape(-1, D).to(torch.bfloat16); y = out[0].reshape(-1, D).float()
        u, v = F.linear(x, W13[k]).chunk(2, -1); h = (F.silu(u) * v).float()   # (N, F)
        G[k].addmm_(h.T, h); B[k].addmm_(h.T, y)
    return f
hs = [m.register_forward_hook(hook2(k)) for k, (_, m) in enumerate(moes)]
with torch.no_grad():
    for ids, _ in rows: fwd(ids)
for h in hs: h.remove()
print('REFIT stats collected', round(time.time() - t0), 's', flush=True)
# ---------------- assemble the dense checkpoint ----------------
C = torch.load(a.teacher, map_location='cpu', mmap=True, weights_only=False); sd = {}
for kk, v in C['model'].items():
    if '.ffn.' not in kk: sd[kk] = v
gen = torch.Generator().manual_seed(a.seed); rep = {}
for i, b in enumerate(model.blocks):
    if not b.is_moe:                                              # dense blocks 0-1: keep 6144 units, pad with new ones
        w13 = C['model'][f'blocks.{i}.ffn.w13.weight'].float(); w2 = C['model'][f'blocks.{i}.ffn.w2.weight'].float()
        f0 = w2.shape[1]; extra = a.ff - f0
        g0, u0 = w13.chunk(2, 0); ng = torch.randn(extra, D, generator=gen) * 0.02; nu = torch.randn(extra, D, generator=gen) * 0.02
        sd[f'blocks.{i}.ffn.w13.weight'] = torch.cat([g0, ng, u0, nu]).to(torch.bfloat16)
        sd[f'blocks.{i}.ffn.w2.weight'] = torch.cat([w2, torch.zeros(D, extra)], 1).to(torch.bfloat16)
        continue
    k = [kk for kk, (bi, _) in enumerate(moes) if bi == i][0]
    g = G[k].double(); lam = a.lam * g.diagonal().mean()
    W = torch.linalg.solve(g + lam * torch.eye(a.ff, device='cuda', dtype=torch.float64), B[k].double())   # (F, d)
    sd[f'blocks.{i}.ffn.w13.weight'] = W13[k].cpu()
    sd[f'blocks.{i}.ffn.w2.weight'] = W.T.contiguous().to(torch.bfloat16).cpu()             # (d, F)
    rep[i] = dict(kept_energy=float((score[k] * w2n[k].double()).flatten()[keep[k][0] * H + keep[k][1]].sum() / (score[k] * w2n[k].double()).sum()),
                  experts_touched=int(keep[k][0].unique().numel()), lam=float(lam))
cfg = json.load(open('/opt/keyframe-v12-20261106/kf7b65_cfg.json')); cfg.update(n_dense=cfg['n_layer'], dense_ff=a.ff)
json.dump(cfg, open(a.out_cfg, 'w'), indent=2)
C = dict(C); C['model'] = sd; C['cfg'] = dict(C.get('cfg') or {}, n_dense=cfg['n_layer'], dense_ff=a.ff) if isinstance(C.get('cfg'), dict) else cfg
C['dense_init'] = dict(teacher=a.teacher, ff=a.ff, rows=len(rows), lam=a.lam, layers=rep)
torch.save(C, a.out)
tot = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
print('DENSE_INIT', a.out, 'params', round(tot / 1e9, 3), 'B', 'cfg', a.out_cfg, round(time.time() - t0), 's', flush=True)
