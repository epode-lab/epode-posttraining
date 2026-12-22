"""Compare expert-removal allocations on held-out validation rows (2026-11-28, progressive pruning). The s1 allocation from
measured probe-loss sensitivity gave val_chat 1.271 after masking, worse than a small test run (1.153), so the budget rule
is chosen on held-out data instead of trusted. Candidates are built from a calib_razor.py json (per-layer HOPE greedy order
and its local-distortion curve) and scored by masked CE on pack_v5_val (chat) and kdpack_val (text) rows.
usage: eval_masks.py CKPT CALIB.json [EXTRA_PLAN.json ...]   prints MASKEVAL lines and MASKBEST"""
import contextlib, json, sys
import torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import train_chat as TC, keyframe_extreme_backend as backend
ck, cj, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
backend.configure_performance(True); backend.enable_fa4()
model, c, _ = TC.load('saga7b', ck); model.eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if p.dim() >= 2 and not n.endswith('router'): p.data = p.data.to(torch.bfloat16)
moes = {i: b.ffn for i, b in enumerate(model.blocks) if b.is_moe}; base_bias = {i: m.bias.clone() for i, m in moes.items()}
J = json.load(open(cj)); sens = {int(k): v for k, v in J['sens'].items()}; REM = sum(len(v) for v in J['plan'].values())
VAL = {'chat': TC.Packed('/opt/saga_chat/data/pack_v5_val', c.seq), 'text': TC.Packed('/dev/shm/kdpack_val', c.seq)}
class NoShadow:
    @contextlib.contextmanager
    def on(self, train=False): yield


def score(plan):
    with torch.no_grad():
        for i, m in moes.items():
            m.bias.copy_(base_bias[i])
            for e in plan.get(i, []): m.bias[e] = -1e4
        r = {k: TC.val_loss(model, NoShadow(), v, c, 0, rows=48) for k, v in VAL.items()}
    r['mean'] = (r['chat'] + r['text']) / 2; return r


def alloc(cost_units):   # cost_units[i] = per-removal costs (non-decreasing) for layer i; global greedy, sequential per layer
    u = sorted((v + 1e-9 * j, i, j) for i, vs in cost_units.items() for j, v in enumerate(vs)); a = {i: 0 for i in cost_units}
    for v, i, j in u:
        if sum(a.values()) >= REM: break
        if j == a[i]: a[i] += 1
    return {i: sens[i]['order'][:a[i]] for i in a}


def convex(xs):
    out, last = [], 0.0
    for x in xs: last = max(last, x); out.append(last)
    return out


ly = [i for i in sens if sens[i].get('room')]
cands = {'measured': {int(k): v for k, v in J['plan'].items()},
         'uniform': {i: sens[i]['order'][:REM // len(ly) + (1 if k < REM % len(ly) else 0)] for k, i in enumerate(ly)}}
# local relative distortion (HOPE 1_S^T Q 1_S, already normalised by the layer's output energy), increments per removal
qinc = {i: convex([sens[i]['q_curve'][0]] + [sens[i]['q_curve'][j] - sens[i]['q_curve'][j - 1] for j in range(1, len(sens[i]['q_curve']))]) for i in ly}
cands['qglobal'] = alloc(qinc)
cands['qglobal_cap6'] = alloc({i: v[:6] for i, v in qinc.items()})
for f in extra: cands[f.split('/')[-1]] = {int(k): v for k, v in json.load(open(f))['plan'].items()}
res = {}
print('MASKEVAL base', json.dumps({k: round(v, 5) for k, v in score({}).items()}), flush=True)
for name, plan in cands.items():
    res[name] = score(plan)
    print('MASKEVAL', name, json.dumps({k: round(v, 5) for k, v in res[name].items()}), {i: len(v) for i, v in plan.items() if v}, flush=True)
best = min(res, key=lambda k: res[k]['mean'])
json.dump(dict(best=best, plan={str(i): v for i, v in cands[best].items()}, scores=res), open(cj.replace('.json', '_best.json'), 'w'))
print('MASKBEST', best, json.dumps({k: round(v, 5) for k, v in res[best].items()}), flush=True)
