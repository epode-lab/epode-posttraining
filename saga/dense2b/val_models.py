"""Masked validation CE of checkpoints on chat (pack_v5_val), text (kdpack_val) and code / maths (pack_coder4_val) rows, to pick
the distillation teacher per data type. usage: val_models.py CFG.json CKPT [CKPT ...]"""
import contextlib, json, os, sys
import torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
os.environ['EPODE_SAGA_CFG'] = sys.argv[1]
import train_chat as TC, keyframe_extreme_backend as backend
backend.configure_performance(True); backend.enable_fa4()
class NoShadow:
    @contextlib.contextmanager
    def on(self, train=False): yield
VAL = {'chat': '/opt/saga_chat/data/pack_v5_val', 'text': '/dev/shm/kdpack_val', 'code': '/opt/saga_chat/data/pack_coder4_val'}
for ck in sys.argv[2:]:
    m, c, _ = TC.load('saga7b', ck); m.eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2 and not n.endswith('router'): p.data = p.data.to(torch.bfloat16)
        r = {k: round(TC.val_loss(m, NoShadow(), TC.Packed(v, c.seq), c, 0, rows=96), 5) for k, v in VAL.items()}
    print('VALM', ck, json.dumps(r), flush=True)
    del m; torch.cuda.empty_cache()
