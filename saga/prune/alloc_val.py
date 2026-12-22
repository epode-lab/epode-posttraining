"""Layer-wise removal budget measured on held-out validation rows (2026-11-28, progressive pruning). The probe-loss budget of
calib_razor.py mis-ranked the layers (s1: val_chat 1.265 after masking vs 1.169 for the same expert order with a different
per-layer allocation), so the allocation is now measured on the quantity that matters: masked CE on pack_v5_val (chat) +
kdpack_val (text) rows, half / half. Expert order inside a layer stays the HOPE greedy order from calib_razor.py.
Rounds: each round masks, for every layer on top of the current plan, its next 4 (and next 8) experts, measures the val
loss increase, and gives the round's share of removals to the layers with the lowest measured cost per expert (so
interactions with what earlier rounds removed are seen). Then the final plan is checked against plain alternatives.
usage: alloc_val.py CKPT CALIB.json OUT_CKPT OUT_JSON [--remove 88] [--rounds 2] [--rows 24]"""
import argparse, contextlib, json, sys, time
import torch
ap = argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('calib'); ap.add_argument('out_ckpt'); ap.add_argument('out_json')
ap.add_argument('--remove', type=int, default=88); ap.add_argument('--rounds', type=int, default=2); ap.add_argument('--rows', type=int, default=24)
ap.add_argument('--max-step', type=int, default=8)
a = ap.parse_args()
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import train_chat as TC, keyframe_extreme_backend as backend
backend.configure_performance(True); backend.enable_fa4()
model, c, _ = TC.load('saga7b', a.ckpt); model.eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if p.dim() >= 2 and not n.endswith('router'): p.data = p.data.to(torch.bfloat16)
moes = {i: b.ffn for i, b in enumerate(model.blocks) if b.is_moe}; base_bias = {i: m.bias.clone() for i, m in moes.items()}
J = json.load(open(a.calib)); sens = {int(k): v for k, v in J['sens'].items()}
order = {i: s.get('order', []) for i, s in sens.items()}
VAL = {'chat': TC.Packed('/opt/saga_chat/data/pack_v5_val', c.seq), 'text': TC.Packed('/dev/shm/kdpack_val', c.seq)}
class NoShadow:
    @contextlib.contextmanager
    def on(self, train=False): yield


def score(plan, rows):
    with torch.no_grad():
        for i, m in moes.items():
            m.bias.copy_(base_bias[i])
            for e in plan.get(i, []): m.bias[e] = -1e4
        r = {k: TC.val_loss(model, NoShadow(), v, c, 0, rows=rows) for k, v in VAL.items()}
    r['mean'] = (r['chat'] + r['text']) / 2; return r


t0 = time.time(); cnt = {i: 0 for i in order}; hist = []
per_round = [a.remove // a.rounds + (1 if r < a.remove % a.rounds else 0) for r in range(a.rounds)]
for rd, quota in enumerate(per_round):
    cur = {i: order[i][:cnt[i]] for i in order}; base = score(cur, a.rows)['mean']; units = []
    for i in order:
        room = min(len(order[i]) - cnt[i], a.max_step)
        if room <= 0: continue
        prev_k, prev_v, last = 0, 0.0, 0.0
        for kk in sorted({min(4, room), room}):
            p = dict(cur); p[i] = order[i][:cnt[i] + kk]; dv = score(p, a.rows)['mean'] - base
            per = max(max(dv - prev_v, 0.0) / (kk - prev_k), last); last = per
            for j in range(prev_k, kk): units.append((per + 1e-9 * j, i, j))
            prev_k, prev_v = kk, dv
        print('VALSENS round', rd, 'block', i, 'have', cnt[i], 'cost/expert', round(last, 5), round(time.time() - t0), 's', flush=True)
    units.sort(); add = {i: 0 for i in order}
    for v, i, j in units:
        if sum(add.values()) >= quota: break
        if j == add[i]: add[i] += 1
    for i in order: cnt[i] += add[i]
    hist.append(dict(round=rd, base=base, add={i: n for i, n in add.items() if n}))
    print('VALROUND', rd, json.dumps({i: n for i, n in add.items() if n}), flush=True)
plan = {i: order[i][:cnt[i]] for i in order if cnt[i]}
L = [i for i in order if order[i]]
uni = {i: order[i][:a.remove // len(L) + (1 if k < a.remove % len(L) else 0)] for k, i in enumerate(L)}
final = {name: score(p, 48) for name, p in (('valalloc', plan), ('uniform', uni), ('calib', {int(k): v for k, v in J['plan'].items()}))}
best = min(final, key=lambda k: final[k]['mean']); plan = {'valalloc': plan, 'uniform': uni, 'calib': {int(k): v for k, v in J['plan'].items()}}[best]
for k, v in final.items(): print('VALFINAL', k, json.dumps({x: round(y, 5) for x, y in v.items()}), flush=True)
# masked checkpoint: the input checkpoint with the plan's experts added to its removed set
C = torch.load(a.ckpt, map_location='cpu', mmap=True, weights_only=False); sd = dict(C['model'])
dead = {}
for i, m in moes.items():
    b = base_bias[i].clone().cpu()
    for e in plan.get(i, []): b[e] = -1e4
    sd[f'blocks.{i}.ffn.bias'] = b.float(); dead[i] = [e for e in range(b.numel()) if b[e] < -1e3]
per_exp = 3 * c.exp_ff * c.d; tot = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
eff = tot - sum(len(v) for v in dead.values()) * per_exp; live = sum(c.n_exp - len(v) for v in dead.values())
C = dict(C); C['model'] = sd; C['pruned_mask'] = dict(dead=dead, from_ckpt=a.ckpt, step_removed=plan, rule=best)
torch.save(C, a.out_ckpt)
json.dump(dict(best=best, plan={str(i): v for i, v in plan.items()}, dead={str(i): v for i, v in dead.items()}, final=final, rounds=hist,
               mean_live=live / len(moes), eff_params=eff), open(a.out_json, 'w'))
print('ALLOC_STEP', json.dumps(dict(rule=best, val=final[best], mean_live=round(live / len(moes), 2), eff_params_B=round(eff / 1e9, 3),
      alloc={i: len(v) for i, v in plan.items() if v})), round(time.time() - t0), 's', flush=True)
