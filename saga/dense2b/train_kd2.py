"""Distillation of Saga 7B MoE into the ~2B dense student (2026-11-28; built from train_kd.py, the pruning distiller).
Changes against train_kd.py:
  * student / teacher configs are separate (--student-cfg, --teacher-cfg: names of cfg json files in /opt/keyframe-v12-20261106)
  * two teachers: --teacher (Chat v5) on the --data micro-batches (general text + chat), --teacher2 (Coder4: best HumanEval /
    MMLU / GSM8K of the 7B family) on the --data2 micro-batches (maths / code SFT + verified completion code), --share2 of the
    micro-batches of every step; each micro-batch is distilled from its own teacher
  * layer-local loss on every block: the student FFN (dense SwiGLU) on the teacher's own FFN input must give the teacher FFN
    output (MoE routed + shared, or the dense FFN of blocks 0-1), relative squared error
  * validation on chat (pack_v5_val), text (kdpack_val) and code / maths (pack_coder4_val) rows
Loss per micro-batch: KL(teacher || student) over loss positions (T = 1, soft-capped) + beta * layer-local + ce_w * CE.
usage: train_kd2.py --init DENSE.pt --student-cfg kf2b_dense_cfg.json --teacher T.pt [--teacher2 T2.pt --data2 DIR --share2 0.25]
                    --data DIR --out OUT --steps N"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import train_chat as TC
from train_chat import K, backend, NorMuon, lr_factor, Packed, Prefetch, to_dev, val_loss


def kl_chunk(hs, ht, ws, wt, cap):
    ls = F.linear(hs.to(ws.dtype), ws).float(); ls = cap * torch.tanh(ls / cap)
    with torch.no_grad():
        lt = F.linear(ht.to(wt.dtype), wt).float(); lt = cap * torch.tanh(lt / cap); lpt = F.log_softmax(lt, -1); pt = lpt.exp()
    return (pt * (lpt - F.log_softmax(ls, -1))).sum()


def load_as(path, cfg):
    os.environ['EPODE_SAGA_CFG'] = cfg
    return TC.load('saga7b', path)


def frozen_teacher(path, cfg, compile_):
    t, c, _ = load_as(path, cfg); t.eval()
    with torch.no_grad():
        for n, p in t.named_parameters():
            p.requires_grad_(False)
            if p.dim() >= 2 and not n.endswith('router'): p.data = p.data.to(torch.bfloat16)
    cap = {}
    for i, b in enumerate(t.blocks):
        b.ffn.register_forward_hook(lambda mod, inp, out, i=i: cap.__setitem__(i, (inp[0].detach(), (out[0] if isinstance(out, tuple) else out).detach())))
    if compile_:
        for b in t.blocks: b.compile(dynamic=False)
    return t, cap


class _V:
    def __init__(s, a, idx): s.a, s.idx = a, idx
    def __getitem__(s, i): return s.a[s.idx[i]]


class Sub:
    """rows of a Packed set selected by index (Prefetch only uses n / rows[...] / mask[...] / meta)"""
    def __init__(s, P, idx): s.n, s.rows, s.mask, s.meta = len(idx), _V(P.rows, idx), _V(P.mask, idx), P.meta


def split_text_chat(P):
    """kdpack rows: text rows have every position in the loss, chat rows only assistant positions"""
    full = np.empty(P.n, dtype=bool)
    for i in range(0, P.n, 4096): full[i:i + 4096] = np.asarray(P.mask[i:i + 4096]).all(1)
    return Sub(P, np.flatnonzero(full)), Sub(P, np.flatnonzero(~full))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True); ap.add_argument('--student-cfg', required=True); ap.add_argument('--teacher-cfg', default='kf7b65_cfg.json')
    ap.add_argument('--teacher', required=True, help='teacher of the chat rows of --data'); ap.add_argument('--teacher-text', default='', help='teacher of the text rows of --data (default --teacher)')
    ap.add_argument('--teacher2', default='', help='teacher of --data2'); ap.add_argument('--data', required=True)
    ap.add_argument('--data2', default=''); ap.add_argument('--share2', type=float, default=0.0625); ap.add_argument('--share-chat', type=float, default=0.25)
    ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--micro', type=int, default=4); ap.add_argument('--accum', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--emb-lr', type=float, default=2e-5)
    ap.add_argument('--warmup', type=int, default=50); ap.add_argument('--decay-frac', type=float, default=0.25, help='last fraction of steps in the linear decay')
    ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--ce-w', type=float, default=0.0); ap.add_argument('--kl-chunk', type=int, default=2048)
    ap.add_argument('--local-every', type=int, default=4); ap.add_argument('--teacher-compile', action='store_true')
    ap.add_argument('--save-every', type=int, default=1000); ap.add_argument('--val-every', type=int, default=250)
    ap.add_argument('--seed', type=int, default=20261128)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    K.newton_schulz = torch.compile(K.newton_schulz, dynamic=True)
    TS = {}
    def teacher(p):
        if p not in TS: TS[p] = frozen_teacher(p, a.teacher_cfg, a.teacher_compile)
        return TS[p]
    Tc, capc = teacher(a.teacher); Tt, capt = teacher(a.teacher_text or a.teacher)
    T2, cap2 = teacher(a.teacher2) if a.teacher2 else (None, None)
    model, c, meta = load_as(a.init, a.student_cfg); eot = TC.EOT['saga7b']
    for b in model.blocks: b.compile(dynamic=False)
    muon, flat = [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')): continue
        (muon if p.dim() >= 2 else flat).append(p)
    om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    oa = torch.optim.AdamW([dict(params=[model.emb.base.weight], lr=a.emb_lr, weight_decay=0.), dict(params=flat, lr=a.lr, weight_decay=0.)],
                           betas=(.9, .95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups; base = [g['lr'] for g in groups]
    shadow = K.Shadow(model)
    n2 = int(round(a.accum * a.share2)) if a.teacher2 else 0; nc = int(round(a.accum * a.share_chat)); nt = a.accum - n2 - nc
    d1 = Packed(a.data, c.seq); dtext, dchat = split_text_chat(d1)
    pret = Prefetch(dtext, a.micro, nt, eot, a.seed); prec = Prefetch(dchat, a.micro, nc, eot, a.seed + 2) if nc else None
    pre2 = Prefetch(Packed(a.data2, c.seq), a.micro, n2, eot, a.seed + 1) if n2 else None
    vals = {k: Packed(p, c.seq) for k, p in (('chat', '/opt/saga_chat/data/pack_v5_val'), ('text', a.data + '_val'),
                                             ('code', (a.data2 or '/opt/saga_chat/data/pack_coder4') + '_val')) if os.path.exists(p + '/meta.json')}
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    def do_val(step):
        emit(dict(step=step, **{f'val_{k}': round(val_loss(model, shadow, v, c, eot), 5) for k, v in vals.items()}))
    emit(dict(event='start', args=vars(a), text_rows=dtext.n, chat_rows=dchat.n, micro_text=nt, micro_chat=nc, micro_2=n2, teachers=len(TS),
              params=sum(p.numel() for p in model.parameters())))
    do_val(0)
    decay = max(1, int(a.steps * a.decay_frac)); step, t0, seen = 0, time.time(), 0
    def save(tag):
        sd = {k: (v.detach().to('cpu', torch.bfloat16) if v.is_floating_point() and v.dim() >= 2 else v.detach().cpu()) for k, v in model.state_dict().items()}
        p = f'{a.out}/{tag}.pt'
        torch.save(dict(model=sd, cfg=meta['cfg'], rope=meta['rope'], step=step, kind='saga7b', mode='kd_dense', args=vars(a)), p + '.tmp')
        os.replace(p + '.tmp', p); emit(dict(event='saved', step=step, path=p))
    while step < a.steps:
        f = lr_factor(step, a.steps, a.warmup, 'wsd', 0, decay)
        for g, b in zip(groups, base): g['lr'] = b * f
        mbt, valid, ep = pret.get(); mbs = [(m, Tt, capt) for m in mbt]
        for pre, T, cap in ((prec, Tc, capc), (pre2, T2, cap2)):
            if pre:
                mb, v, _ = pre.get(); mbs += [(m, T, cap) for m in mb]; valid += v
        tkl = torch.zeros((), device='cuda'); tloc = torch.zeros((), device='cuda'); tce = torch.zeros((), device='cuda')
        with shadow.on(train=True):
            nloc = len(range(0, len(mbs), a.local_every))
            for mi, (mb, T, cap) in enumerate(mbs):
                x, y, mk = to_dev(mb, c)
                keep = (y != -100).reshape(-1)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    cap.clear(); ht = T.hidden(x, mk).reshape(-1, c.d)[keep]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hs = model.hidden(x, mk).reshape(-1, c.d)[keep]
                ws = model.head.weight.to(torch.bfloat16); kl = 0.0
                for i in range(0, hs.size(0), a.kl_chunk):
                    kl = kl + checkpoint(kl_chunk, hs[i:i + a.kl_chunk], ht[i:i + a.kl_chunk], ws, T.head.weight, c.softcap, use_reentrant=False)
                loss = kl / valid
                if a.ce_w:
                    t = y.reshape(-1)[keep]; ce = 0.0
                    for i in range(0, hs.size(0), 4096):
                        ce = ce + checkpoint(K.ce_chunk, hs[i:i + 4096].to(ws.dtype), ws, t[i:i + 4096], c.softcap, use_reentrant=False)
                    loss = loss + a.ce_w * ce / valid; tce += (ce / valid).detach()
                loss.backward(); tkl += (kl / valid).detach()
                if a.beta and mi % a.local_every == 0:   # every student FFN on the teacher's FFN input must give the teacher's FFN output
                    for i, b in enumerate(model.blocks):
                        xt, yt = cap[i]
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            ys = b.ffn(xt)
                        ys = ys[0] if isinstance(ys, tuple) else ys
                        lk = ((ys.float() - yt.float()).pow(2).sum(-1) / yt.float().pow(2).sum(-1).clamp_min(1e-6)).mean() / (len(model.blocks) * nloc)
                        (a.beta * lk).backward(); tloc += lk.detach()
                cap.clear()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        om.step(); oa.step(); backend.clear_head_cache()
        om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        step += 1; seen += a.accum * a.micro * c.seq
        if step % 10 == 0 or step == 1:
            torch.cuda.synchronize(); dt = time.time() - t0
            emit(dict(step=step, kl=round(tkl.item(), 4), local=round(tloc.item(), 4), ce=round(tce.item(), 4), gnorm=round(float(gn), 3),
                      lr=round(groups[0]['lr'], 8), epoch=round(ep, 3), tok_s=round(seen / dt), peak_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)))
            t0, seen = time.time(), 0
        if step % a.val_every == 0 or step == a.steps: do_val(step)
        if step % a.save_every == 0 or step == a.steps: save(f'step_{step:06d}')
    for pre in (pret, prec, pre2):
        if pre: pre.close()
    emit(dict(event='done', step=step))


if __name__ == '__main__':
    main()
