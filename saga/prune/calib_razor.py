"""One progressive-pruning step for Saga Chat (plan: multi-domain calibration -> RAZOR / HOPE replaceability ->
layer-wise budget -> progressive pruning -> router / selective expert distillation).
Pruning here is a routing mask: a removed expert gets balancing bias -1e4, so the top-k never selects it, in training
(keyframe MoE), in the HF port and in vLLM (FusedMoE e_score_correction_bias). The weights are sliced out only for the
final export, so no model code changes.
For the current model (already-removed experts stay removed), on 7 domain probe sets (knowledge, general text, maths,
code, IF, NLI, multi-turn chat; training-side data only):
  RAZOR  per MoE layer and token, the change of the layer output if expert e is removed and the router refills the slot
         with its next choice (top-5 computed once, weights renormalised over the new set): D_e(x) = y'(x) - y(x)
  HOPE   second order: Q[e, f] = sum_x <D_e(x), D_f(x)>, so removing a set S costs about 1_S^T Q 1_S (pairwise
         interactions, not independent scores); Q is normalised per domain by that layer's output energy and the
         domains are weighted (knowledge / general first: the goal is judged on avg8 / MMLU)
  budget for every layer the greedy set (min 1_S^T Q 1_S) of 4 and of 8 experts is really masked and the domain-weighted
         probe loss re-measured; the removals of this step go where the measured loss per removed expert is lowest
         (sensitive layers keep more), at most 8 per layer per step and at least MIN_LIVE experts per layer left
usage: calib_razor.py CKPT OUT_CKPT OUT_JSON --remove 88 [--n 48] [--min-live 16] [--max-step 8]"""
import argparse, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('out_ckpt'); ap.add_argument('out_json')
ap.add_argument('--remove', type=int, default=88); ap.add_argument('--n', type=int, default=48); ap.add_argument('--maxlen', type=int, default=1536)
ap.add_argument('--min-live', type=int, default=16); ap.add_argument('--max-step', type=int, default=8); ap.add_argument('--sens-rows', type=int, default=16)
a = ap.parse_args()
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import train_chat as TC, keyframe_extreme_backend as backend, chat_format as CF
from tokenizers import Tokenizer
DEAD = -1e4
WD = dict(knowledge=.25, general=.25, maths=.12, code=.12, ifx=.10, nli=.08, chat=.08)
backend.configure_performance(True); backend.enable_fa4()
model, c, meta = TC.load('saga7b', a.ckpt); model.eval()
with torch.no_grad():   # inference copy: bf16 matrices (router and the bias stay fp32, as the forward expects)
    for n_, p in model.named_parameters():
        if p.dim() >= 2 and not n_.endswith('router'): p.data = p.data.to(torch.bfloat16)
for p in model.parameters(): p.requires_grad_(False)
moes = [(i, b.ffn) for i, b in enumerate(model.blocks) if b.is_moe]; E, K = c.n_exp, c.top_k
dead0 = {i: [e for e in range(E) if m.bias[e].item() < -1e3] for i, m in moes}
# ---------------- probes (training-side data; none from a benchmark test set) ----------------
R = random.Random(20261128); enc = CF.encoder('saga7b'); TOK = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
MX = '/opt/saga_chat/data/mix'


def chat_rows(files, n):
    rows = []
    for f in files:
        for l in open(f'{MX}/{f}'):
            r = json.loads(l)
            if r.get('messages') and r['messages'][-1]['role'] == 'assistant': rows.append(r['messages'])
    R.shuffle(rows); out = []
    for msgs in rows:
        ids, mask = CF.render('saga7b', msgs, enc)
        if 32 < len(ids) <= a.maxlen and sum(mask) > 8: out.append((ids, mask))
        if len(out) >= n: break
    return out


def plain_rows(texts, n):
    out = []
    for t in texts:
        ids = ([0] + TOK.encode(t).ids)[:a.maxlen]
        if len(ids) > 64: out.append((ids, [0] + [1] * (len(ids) - 1)))
        if len(out) >= n: break
    return out


rep = np.memmap('/opt/saga_chat/data/replay_saga.u32', dtype=np.uint32, mode='r'); st = np.flatnonzero(np.asarray(rep[:40_000_000]) == 0)
gen = [TOK.decode(list(map(int, rep[s:min(s + a.maxlen, e)]))) for s, e in zip(st[:-1:97], st[1::97])][:a.n * 2]
code_docs = [json.loads(l)['text'] for l in open('/opt/saga_chat/data/code6/docs.jsonl')]; R.shuffle(code_docs)
PROBES = dict(knowledge=chat_rows(['v5_distill_items_qa.sel.jsonl', 'v5_distill_items_scimcq.sel.jsonl'], a.n),
              general=plain_rows(gen, a.n), maths=chat_rows(['v8_n5_gsm.clean.jsonl', 'v8_n5_math.clean.jsonl'], a.n),
              code=plain_rows(code_docs, a.n), ifx=chat_rows(['v6_n3_ifhard.clean.jsonl'], a.n),
              nli=chat_rows(['v5_distill_sem_nli.sel.jsonl'], a.n), chat=chat_rows(['v6_n3_mt.clean.jsonl'], a.n))
print('PROBES', {k: (len(v), sum(sum(m) for _, m in v)) for k, v in PROBES.items()}, flush=True)


def fwd(ids):
    x = torch.tensor([ids], device='cuda'); T = x.size(1)
    cu = torch.tensor([0, T], dtype=torch.int32, device='cuda')
    mk = (backend.VarlenMask(cu, T, c.window), backend.VarlenMask(cu, T, 0))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model.hidden(x, mk)


def row_loss(ids, mask):
    h = fwd(ids[:-1]).reshape(-1, c.d)
    logits = F.linear(h, model.head.weight.to(h.dtype)).float(); logits = c.softcap * torch.tanh(logits / c.softcap)
    t = torch.tensor(ids[1:], device='cuda'); m = torch.tensor(mask[1:], device='cuda', dtype=torch.float32)
    return (F.cross_entropy(logits, t, reduction='none') * m).sum().item(), m.sum().item()


def probe_loss(nrows):   # domain-weighted mean loss
    tot = 0.0
    for d, rows in PROBES.items():
        s = n = 0.0
        for ids, mask in rows[:nrows]:
            l, k = row_loss(ids, mask); s += l; n += k
        tot += WD[d] * s / max(n, 1)
    return tot


# ---------------- RAZOR deviations + HOPE pairwise matrix, per domain ----------------
STAT = {}
def hook(k):
    def f(mod, inp, out):
        x = inp[0].reshape(-1, c.d).float(); N = x.size(0)
        sc = torch.sigmoid(F.linear(x, mod.router.float()))
        top = torch.topk(sc + mod.bias.float(), K + 1, dim=-1).indices          # 4 chosen + the refill candidate
        w = sc.gather(-1, top)                                                  # (N, 5)
        xb = x.to(torch.bfloat16); O = torch.zeros(N, K + 1, c.d, device=x.device)
        for e in top.unique().tolist():
            r, j = (top == e).nonzero(as_tuple=True)
            h = F.linear(xb[r], mod.w13[e]); g1, g2 = h.chunk(2, -1)
            O[r, j] = F.linear(F.silu(g1) * g2, mod.w2[e]).float()
        w4 = w[:, :K]; Wsum = w4.sum(-1, keepdim=True)
        y = (w4.unsqueeze(-1) * O[:, :K]).sum(1) / Wsum                         # routed output
        ysh = y + mod.shared(xb).float()
        num = (w4.unsqueeze(-1) * O[:, :K]).sum(1, keepdim=True) - w4.unsqueeze(-1) * O[:, :K] + (w[:, K:].unsqueeze(-1) * O[:, K:])
        den = (Wsum - w4 + w[:, K:]).unsqueeze(-1)
        D = num / den - y.unsqueeze(1)                                          # (N, 4, d): remove slot j, refill with #5
        G = torch.einsum('njd,nkd->njk', D, D)                                  # (N, 4, 4)
        idx = top[:, :K]
        s = STAT[k]
        s['Q'].index_put_((idx.unsqueeze(-1).expand(-1, K, K).reshape(-1), idx.unsqueeze(1).expand(-1, K, K).reshape(-1)),
                          G.reshape(-1).double(), accumulate=True)
        s['energy'] += float((ysh ** 2).sum()); s['freq'].index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=x.device, dtype=torch.float64))
    return f


t0 = time.time(); QD = {}
hs = [m.register_forward_hook(hook(k)) for k, (_, m) in enumerate(moes)]
with torch.no_grad():
    for d, rows in PROBES.items():
        for k in range(len(moes)): STAT[k] = dict(Q=torch.zeros(E, E, dtype=torch.float64, device='cuda'), energy=0.0, freq=torch.zeros(E, dtype=torch.float64, device='cuda'))
        for ids, _ in rows: fwd(ids)
        QD[d] = [(STAT[k]['Q'] / max(STAT[k]['energy'], 1e-9)).cpu() for k in range(len(moes))]
        print('RAZOR', d, round(time.time() - t0), 's', flush=True)
for h in hs: h.remove()
Q = [sum(WD[d] * QD[d][k] for d in QD) for k in range(len(moes))]


def greedy(k, n, dead):   # HOPE-style: grow S minimising 1_S^T Q 1_S over live experts
    q = Q[k]; S = []; live = [e for e in range(E) if e not in dead]; curve = []
    for _ in range(n):
        best = min((e for e in live if e not in S), key=lambda e: q[e, e].item() + 2 * sum(q[e, f].item() for f in S))
        S.append(best); curve.append(float(sum(q[i, j].item() for i in S for j in S)))
    return S, curve


# ---------------- layer-wise budget from measured probe loss ----------------
def set_dead(mod, ids, val):
    for e in ids: mod.bias[e] = val


with torch.no_grad():
    base = probe_loss(a.sens_rows) if a.sens_rows else 0.0; sens = {}
    for k, (bi, m) in enumerate(moes):
        room = min(a.max_step, E - len(dead0[bi]) - a.min_live)
        if room <= 0: sens[bi] = dict(room=0); continue
        S, curve = greedy(k, room, dead0[bi]); old = m.bias.clone(); pts = {}
        for kk in sorted({min(4, room), room}):   # --sens-rows 0: orders only (alloc_val.py measures the budget on held-out rows)
            if a.sens_rows: set_dead(m, S[:kk], DEAD); pts[kk] = probe_loss(a.sens_rows) - base; m.bias.copy_(old)
            else: pts[kk] = 0.0
        sens[bi] = dict(room=room, order=S, dloss=pts, q_curve=curve[:room])
        print('SENS block', bi, 'live', E - len(dead0[bi]), {kk: round(v, 4) for kk, v in pts.items()}, round(time.time() - t0), 's', flush=True)
# marginal measured loss per removed expert (piecewise linear through 0, 4, room), global greedy allocation
units = []
for bi, s in sens.items():
    if not s['room']: continue
    ks = sorted(s['dloss']); prev_k, prev_v, last = 0, 0.0, 0.0
    for kk in ks:   # convex: a later removal in a layer never counts as cheaper than an earlier one
        per = max(max(s['dloss'][kk] - prev_v, 0.0) / (kk - prev_k), last); last = per
        for j in range(prev_k, kk): units.append((per + 1e-6 * j, bi, j))
        prev_k, prev_v = kk, s['dloss'][kk]
units.sort(); alloc = {bi: 0 for bi in sens}
for per, bi, j in units:
    if sum(alloc.values()) >= a.remove: break
    if j == alloc[bi]: alloc[bi] += 1
plan = {bi: sens[bi]['order'][:alloc[bi]] if alloc[bi] else [] for bi in sens}
with torch.no_grad():
    for k, (bi, m) in enumerate(moes): set_dead(m, plan[bi], DEAD)
    after = probe_loss(a.sens_rows) if a.sens_rows else 0.0
# ---------------- write the masked checkpoint (training format, same as the input) ----------------
C = torch.load(a.ckpt, map_location='cpu', mmap=True, weights_only=False); sd = dict(C['model'])
for bi, m in moes: sd[f'blocks.{bi}.ffn.bias'] = m.bias.detach().float().cpu().clone()
dead = {bi: sorted(dead0[bi] + plan[bi]) for bi, _ in moes}
live = sum(E - len(v) for v in dead.values()); per_exp = 2 * c.exp_ff * c.d + c.d * c.exp_ff
tot = sum(v.numel() for v in sd.values() if torch.is_tensor(v)); eff = tot - sum(len(v) for v in dead.values()) * per_exp
C = dict(C); C['model'] = sd; C['pruned_mask'] = dict(dead=dead, from_ckpt=a.ckpt, step_removed=plan)
torch.save(C, a.out_ckpt)
json.dump(dict(ckpt=a.ckpt, base_probe_loss=base, after_probe_loss=after, alloc=alloc, plan=plan, dead=dead, sens=sens,
               live_experts=live, mean_live=live / len(moes), eff_params=eff, weights=WD), open(a.out_json, 'w'))
print('RAZOR_STEP', json.dumps(dict(removed=sum(alloc.values()), mean_live=round(live / len(moes), 2), eff_params_B=round(eff / 1e9, 3),
      probe_loss=round(base, 4), after=round(after, 4), alloc={b: v for b, v in alloc.items() if v}), default=str), round(time.time() - t0), 's', flush=True)
