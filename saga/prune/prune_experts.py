"""Prune Saga 7B MoE experts (2026-11-28). Keeps the N most important experts of every MoE layer by the REAP score from
calib_experts.py (router-weighted output norm; ties broken by frequency) and slices router / w13 / w2 / bias along the expert
dimension. Routing stays top-k over the survivors with renormalised weights, so nothing else changes. Writes the pruned training
checkpoint (cfg n_exp = N) and a model config kf7b65_e{N}_cfg.json next to kf7b65_cfg.json, to be selected by EPODE_SAGA_CFG.
usage: prune_experts.py CKPT.pt CALIB.json N OUT.pt"""
import json, sys, torch
ck, calib, N, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
EMAP = sys.argv[5] if len(sys.argv) > 5 else None   # expert_map.py output: protect experts whose removal hurts knowledge / code / maths
PROTECT = ('knowledge', 'general', 'code', 'maths')
R = '/opt/keyframe-v12-20261106'
C = torch.load(ck, map_location='cpu', mmap=True, weights_only=False); sd = C['model']
cal = json.load(open(calib))['layers']
emap = json.load(open(EMAP)) if EMAP else None
keep_report = {}
for name, st in cal.items():
    # module names from the HF port: model.layers.{i}.ffn or blocks.{i}.ffn; take the block index
    parts = name.split('.'); i = next(int(p) for p in parts if p.isdigit())
    pre = f'blocks.{i}.ffn.'
    reap = torch.tensor(st['reap']); freq = torch.tensor(st['freq'])
    score = reap / reap.sum()
    if emap:   # + the largest normalised harm of removing the expert in any protected domain (first-order, from expert_map.py)
        k = emap['moe_blocks'].index(i); harm = torch.zeros_like(score)
        for dom in PROTECT:
            a_ = torch.tensor(emap['domains'][dom]['attr'][k]).clamp(min=0)
            if a_.sum() > 0: harm = torch.maximum(harm, a_ / a_.sum())
        score = score + harm
    order = sorted(range(len(reap)), key=lambda e: (-score[e].item(), -freq[e].item()))
    keep = sorted(order[:N]); keep_report[i] = dict(keep=keep, dropped_share=round(1 - reap[keep].sum().item() / reap.sum().item(), 4))
    ki = torch.tensor(keep)
    for key in ('router', 'w13', 'w2', 'bias'):
        sd[pre + key] = sd[pre + key].index_select(0, ki).clone()
cfg = json.load(open(f'{R}/kf7b65_cfg.json')); cfg['n_exp'] = N
json.dump(cfg, open(f'{R}/kf7b65_e{N}_cfg.json', 'w'), indent=2)
C = dict(C); C['model'] = sd
if isinstance(C.get('cfg'), dict): C['cfg'] = dict(C['cfg'], n_exp=N)
C['pruned'] = dict(from_ckpt=ck, calib=calib, expert_map=EMAP, n_exp=N, layers=keep_report)
torch.save(C, out)
tot = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
print('PRUNED', out, 'n_exp', N, 'params', round(tot / 1e9, 3), 'B', 'mean dropped REAP share',
      round(sum(r['dropped_share'] for r in keep_report.values()) / len(keep_report), 4), flush=True)
