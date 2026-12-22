"""Distillation-CPT ablation mix (2026-11-27. Same layout as k_mix2.py:
the cleaned English 500M distillation set (reels_en500c: N1 / K / N2 + recovered, decontaminated) plus x24q's own mid41 domains as
replay (their intact files, mid41 weights). Inside the distillation share each domain is weighted by its token count (one even
pass), capped at MAX_EP epochs with the freed share redistributed. Builds reels_kmix3_<tag> (symlinks only), writes code/k_mix3_<tag>.txt.
usage: k_mix3.py TAG STEPS EN_SHARE"""
import os, sys
TAG, STEPS, EN = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
ROWS, SEQ, MAX_EP = 256, 4096, 2.0; TOTAL = STEPS * ROWS * (SEQ + 1)
L = '/opt/saga_loop'; RC = f'{L}/reels_en500c'; R41 = '/opt/keyframe-v12-20261106/runs7b/mid41cfg/reels_mid41'; OUT = f'{L}/reels_kmix3_{TAG}'


def intact(root, name):
    d = f'{root}/{name}'
    if not os.path.isdir(d): return []
    return [os.path.realpath(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.endswith('.u16') and os.path.exists(f'{d}/{f}')]


tok = lambda r, n: sum(os.path.getsize(f) // 2 for f in intact(r, n))
env = open('/opt/keyframe-v12-20261106/runs7b/mid41cfg/mix_mid41.env').read()
spec = env.split('KF_MIX=', 1)[1].split('\n', 1)[0].strip().strip('"\'')
mix41 = {k.strip(): float(v) for k, v in (x.rsplit('=', 1) for x in spec.split(','))}
en = {d: tok(RC, d) for d in sorted(os.listdir(RC)) if os.path.isdir(f'{RC}/{d}')}
en = {d: t for d, t in en.items() if t >= 10 * (SEQ + 1)}
rp = {d: tok(R41, d) for d in mix41}; rp = {d: t for d, t in rp.items() if t >= 10 * (SEQ + 1)}
plan = {d: [EN * t / sum(en.values()), RC, t] for d, t in en.items()}
s41 = sum(mix41[d] for d in rp)
plan.update({d: [(1 - EN) * mix41[d] / s41, R41, t] for d, t in rp.items()})
for _ in range(10):
    over = {n for n, (sh, _, t) in plan.items() if sh * TOTAL / t > MAX_EP + 1e-9}
    if not over: break
    freed = sum(plan[n][0] - MAX_EP * plan[n][2] / TOTAL for n in over)
    for n in over: plan[n][0] = MAX_EP * plan[n][2] / TOTAL
    rest = sum(plan[n][0] for n in plan if n not in over)
    for n in plan:
        if n not in over: plan[n][0] += freed * plan[n][0] / rest
os.makedirs(OUT, exist_ok=True)
for n, (_, r, _) in plan.items():
    link = f'{OUT}/{n}'
    if r == RC:
        if not os.path.lexists(link): os.symlink(f'{r}/{n}', link)
    else:
        os.makedirs(link, exist_ok=True)
        for i, f in enumerate(intact(r, n)):
            t = f'{link}/{i:05d}_{os.path.basename(f)}'
            if not os.path.lexists(t): os.symlink(f, t)
mix = ','.join(f'{n}={plan[n][0]:.6f}' for n in sorted(plan, key=lambda n: -plan[n][0]) if plan[n][0] > 0)
open(f'{L}/code/k_mix3_{TAG}.txt', 'w').write(mix + '\n')
ens = sum(plan[n][0] for n in en)
print(f'TOTAL {TOTAL/1e9:.3f}B tokens, {STEPS} steps; distill share {ens:.3f} ({ens*TOTAL/1e6:.0f}M tok of {sum(en.values())/1e6:.0f}M available)')
for n in sorted(plan, key=lambda n: -plan[n][0])[:40]:
    sh, _, t = plan[n]; print(f'  {n:26s} share {100*sh:5.2f}%  tokens {t/1e6:8.1f}M  epochs {sh*TOTAL/t:.2f}')
print('MIX3_WRITTEN', TAG, len(plan), 'domains')
