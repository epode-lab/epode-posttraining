"""Distillation recovery for the progressively pruned Saga Chat (2026-11-28). Student = the masked checkpoint from
calib_razor.py (removed experts carry bias -1e4); teacher = the full Chat v5 (frozen, bf16). Same training stack as
train_chat.py (its loader, packed data, prefetch, NorMuon + AdamW, bf16 shadow weights, per-block compile).
Loss per step, over the loss positions of the packed rows (text: every token; chat rows: assistant tokens):
  KL(teacher || student) of the next-token distributions (T = 1, both soft-capped as the model), chunked and recomputed
  so no full logits tensor is kept                                                        -> logit distillation
  + beta * mean over MoE layers of || MoE_s(x_t) - y_t ||^2 / || y_t ||^2, where x_t / y_t are the TEACHER's input /
  output of that MoE layer: the pruned layer (router + surviving experts + shared expert) learns to reproduce the full
  layer on the full model's own hidden states                    -> router distillation + selective expert distillation
  + ce_w * plain cross-entropy (default 0)
Router-bias balancing as train_chat, but only over live experts; removed experts stay at -1e4 (never re-centred).
usage: train_kd.py --init MASKED.pt --teacher FULL.pt --data DIR --out OUT --steps N [--beta 0.5] [--lr 5e-5]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import train_chat as TC
from train_chat import K, backend, NorMuon, lr_factor, Packed, Prefetch, to_dev, val_loss
DEAD = -1e3


def kl_chunk(hs, ht, ws, wt, cap):
    ls = F.linear(hs.to(ws.dtype), ws).float(); ls = cap * torch.tanh(ls / cap)
    with torch.no_grad():
        lt = F.linear(ht.to(wt.dtype), wt).float(); lt = cap * torch.tanh(lt / cap); lpt = F.log_softmax(lt, -1); pt = lpt.exp()
    return (pt * (lpt - F.log_softmax(ls, -1))).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True); ap.add_argument('--teacher', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--micro', type=int, default=4); ap.add_argument('--accum', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--emb-lr', type=float, default=1e-5); ap.add_argument('--router-mult', type=float, default=0.3)
    ap.add_argument('--router-bias-lr', type=float, default=2e-4); ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--ce-w', type=float, default=0.0); ap.add_argument('--kl-chunk', type=int, default=2048)
    ap.add_argument('--teacher-compile', action='store_true')
    ap.add_argument('--local-every', type=int, default=2, help='layer-local loss on every n-th micro-batch')
    ap.add_argument('--save-every', type=int, default=100000); ap.add_argument('--val-every', type=int, default=200)
    ap.add_argument('--val-chat', default='/opt/saga_chat/data/pack_v5_val'); ap.add_argument('--seed', type=int, default=20261128)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    K.newton_schulz = torch.compile(K.newton_schulz, dynamic=True)
    # teacher: frozen, bf16 matrices (router / bias / norms fp32), eager (forward hooks on its MoE layers)
    teacher, c, _ = TC.load('saga7b', a.teacher); teacher.eval()
    with torch.no_grad():
        for n, p in teacher.named_parameters():
            p.requires_grad_(False)
            if p.dim() >= 2 and not n.endswith('router'): p.data = p.data.to(torch.bfloat16)
    tmoe = [b.ffn for b in teacher.blocks if b.is_moe]; cap_t = {}
    for k, m in enumerate(tmoe):
        m.register_forward_hook(lambda mod, inp, out, k=k: cap_t.__setitem__(k, (inp[0].detach(), out[0].detach())))
    if a.teacher_compile:
        for b in teacher.blocks: b.compile(dynamic=False)
    model, c, meta = TC.load('saga7b', a.init); eot = TC.EOT['saga7b']
    for b in model.blocks: b.compile(dynamic=False)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    live = [m.bias > DEAD for m in moes]
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')): continue
        (router if n.endswith('router') else muon if p.dim() >= 2 else flat).append(p)
    om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    ag = [dict(params=[model.emb.base.weight], lr=a.emb_lr, weight_decay=0.), dict(params=router, lr=a.lr * a.router_mult, weight_decay=0.),
          dict(params=flat, lr=a.lr, weight_decay=0.)]
    oa = torch.optim.AdamW(ag, betas=(.9, .95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups; base = [g['lr'] for g in groups]
    shadow = K.Shadow(model)
    data = Packed(a.data, c.seq)
    vals = {k: Packed(p, c.seq) for k, p in (('chat', a.val_chat), ('text', a.data + '_val')) if os.path.exists(p + '/meta.json')}
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    def do_val(step):
        emit(dict(step=step, **{f'val_{k}': round(val_loss(model, shadow, v, c, eot), 5) for k, v in vals.items()}))
    nlive = [int(l.sum()) for l in live]
    emit(dict(event='start', args=vars(a), rows=data.n, live_per_layer=nlive, mean_live=round(sum(nlive) / len(nlive), 2)))
    do_val(0)
    pre = Prefetch(data, a.micro, a.accum, eot, a.seed)
    decay = max(1, a.steps - a.warmup); step, t0, seen = 0, time.time(), 0
    W_t = teacher.head.weight
    def save(tag):
        sd = {k: (v.detach().to('cpu', torch.bfloat16) if v.is_floating_point() and v.dim() >= 2 and not k.endswith('router') else v.detach().cpu())
              for k, v in model.state_dict().items()}
        p = f'{a.out}/{tag}.pt'
        torch.save(dict(model=sd, cfg=meta['cfg'], rope=meta['rope'], step=step, kind='saga7b', mode='kd_prune', args=vars(a)), p + '.tmp')
        os.replace(p + '.tmp', p); emit(dict(event='saved', step=step, path=p))
    while step < a.steps:
        f = lr_factor(step, a.steps, a.warmup, 'wsd', 0, decay)
        for g, b in zip(groups, base): g['lr'] = b * f
        mbs, valid, ep = pre.get()
        tkl = torch.zeros((), device='cuda'); tloc = torch.zeros((), device='cuda'); tce = torch.zeros((), device='cuda')
        with shadow.on(train=True):
            nloc = len(range(0, len(mbs), a.local_every))
            for mi, mb in enumerate(mbs):
                x, y, mk = to_dev(mb, c)
                keep = (y != -100).reshape(-1)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    cap_t.clear(); ht = teacher.hidden(x, mk).reshape(-1, c.d)[keep]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hs = model.hidden(x, mk).reshape(-1, c.d)[keep]
                ws = model.head.weight.to(torch.bfloat16); kl = 0.0
                for i in range(0, hs.size(0), a.kl_chunk):
                    kl = kl + checkpoint(kl_chunk, hs[i:i + a.kl_chunk], ht[i:i + a.kl_chunk], ws, W_t, c.softcap, use_reentrant=False)
                loss = kl / valid
                if a.ce_w:
                    t = y.reshape(-1)[keep]; ce = 0.0
                    for i in range(0, hs.size(0), 4096):
                        ce = ce + checkpoint(K.ce_chunk, hs[i:i + 4096].to(ws.dtype), ws, t[i:i + 4096], c.softcap, use_reentrant=False)
                    loss = loss + a.ce_w * ce / valid; tce += (ce / valid).detach()
                loss.backward(); tkl += (kl / valid).detach()
                if a.beta and mi % a.local_every == 0:   # layer-local: the pruned MoE layer on the teacher's own input must give the teacher's output
                    for k, m in enumerate(moes):
                        xt, yt = cap_t[k]
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            ys, _ = m(xt)
                        num = (ys.float() - yt.float()).pow(2).sum(-1); den = yt.float().pow(2).sum(-1).clamp_min(1e-6)
                        lk = (num / den).mean() / (len(moes) * nloc)
                        (a.beta * lk).backward(); tloc += lk.detach()
                cap_t.clear()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        om.step(); oa.step(); backend.clear_head_cache()
        om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        with torch.no_grad():
            loads = torch.stack([m.load for m in moes])
            for m, lv in zip(moes, live):
                ld = m.load[lv]; m.bias[lv] += a.router_bias_lr * torch.sign(ld.mean() - ld)
                m.bias[lv] -= m.bias[lv].mean(); m.bias[~lv] = -1e4; m.load.zero_()
        step += 1; seen += a.accum * a.micro * c.seq
        if step % 10 == 0 or step == 1:
            torch.cuda.synchronize(); dt = time.time() - t0
            emit(dict(step=step, kl=round(tkl.item(), 4), local=round(tloc.item(), 4), ce=round(tce.item(), 4), gnorm=round(float(gn), 3),
                      lr=round(groups[0]['lr'], 8), epoch=round(ep, 3), tok_s=round(seen / dt),
                      router_cv=round(max((l[lv].std() / l[lv].mean()).item() for l, lv in zip(loads, live)), 3),
                      peak_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)))
            t0, seen = time.time(), 0
        if step % a.val_every == 0 or step == a.steps: do_val(step)
        if step % a.save_every == 0 or step == a.steps: save(f'step_{step:06d}')
    pre.close(); emit(dict(event='done', step=step))


if __name__ == '__main__':
    main()
