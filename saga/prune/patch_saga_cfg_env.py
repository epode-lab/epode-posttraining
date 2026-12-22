"""Add an EPODE_SAGA_CFG hook (2026-11-28, expert pruning): every Saga 7B loader reads the fixed model config kf7b65_cfg.json;
with EPODE_SAGA_CFG=kf7b65_e32_cfg.json (a file in /opt/keyframe-v12-20261106) they read that instead. Unset -> unchanged.
Backs each file up as *.bak_cfgenv once. Idempotent."""
import os, shutil
R = '/opt/keyframe-v12-20261106'
EDITS = [
    (f'{R}/runs17/chat/train_chat.py',
     "cfgf = 'kf14_A_cfg.json' if kind == 'verse1b' else 'kf7b65_cfg.json'",
     "cfgf = 'kf14_A_cfg.json' if kind == 'verse1b' else os.environ.get('EPODE_SAGA_CFG', 'kf7b65_cfg.json')"),
    (f'{R}/fast_mc.py',
     "build_direct(a.ckpt, R + '/kf7b65_cfg.json')",
     "build_direct(a.ckpt, R + '/' + os.environ.get('EPODE_SAGA_CFG', 'kf7b65_cfg.json'))"),
    ('/opt/t18ev/fulleval7b.py',
     "build_direct(a.ckpt, R + '/kf7b65_cfg.json')",
     "build_direct(a.ckpt, R + '/' + os.environ.get('EPODE_SAGA_CFG', 'kf7b65_cfg.json'))"),
    (f'{R}/runs17/chat/hf_port.py',
     "'saga7b': dict(cfg=os.path.join(R, 'kf7b65_cfg.json')",
     "'saga7b': dict(cfg=os.path.join(R, os.environ.get('EPODE_SAGA_CFG', 'kf7b65_cfg.json'))"),
]
for path, old, new in EDITS:
    src = open(path).read()
    if new in src: print('ALREADY', path); continue
    assert src.count(old) == 1, (path, src.count(old))
    if not os.path.exists(path + '.bak_cfgenv'): shutil.copy(path, path + '.bak_cfgenv')
    src = src.replace(old, new)
    if 'import os' not in src and '\nimport os' not in src and ' os,' not in src and ', os' not in src:
        src = 'import os\n' + src
    open(path, 'w').write(src); print('PATCHED', path)
