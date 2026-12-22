"""Expert capability map for Saga 7B (goal: find which weights carry which benchmark skills, protect them, train the rest,
use it for pruning). Routing frequency is not taken as expertise; this measures causal contribution.
Probe sets per domain, none from a benchmark test set (decontaminated training-side data), loss on the answer tokens only:
  knowledge  distill items Q&A + science MCQ (chat)      maths   N5 verified GSM / MATH-level (chat)
  code       test-verified completion modules (plain)   nli     semantic NLI (chat)
  if         N3 hard-IF replies that passed the IFEval checkers (chat)   general  pretraining replay text (plain)
Per domain, one forward + backward pass over the probe set gives:
  attr[l][e]  first-order loss change if routed expert e of MoE layer l were removed:
              sum over tokens routed to e of  w_e * < dL/dy , expert_e(x) >   (y = the MoE output; sign: + means removing hurts)
  fisher      sum of squared gradients per module: every routed expert, the shared expert, the router, the dense FFNs and
              the attention of every block (diagonal empirical Fisher, summed per module)
Then a check of the first-order estimates: for each domain the 10 experts with the largest attr plus 10 random ones are really
removed (balancing bias -> -inf, so the router never picks them) and the probe loss is re-measured; Spearman(attr, true dL).
usage: expert_map.py HF_DIR OUT.json [--n 160] [--ablate 10]      (/opt/vllm-venv/bin/python)"""
import argparse, glob, importlib.util, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('hf'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=160); ap.add_argument('--ablate', type=int, default=10); ap.add_argument('--maxlen', type=int, default=1536)
a = ap.parse_args()
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import chat_format as CF
K = 'saga7b'; enc = CF.encoder(K); R = random.Random(20261128)
from tokenizers import Tokenizer
TOK = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')   # plain text (CF.encoder is a function)
_sp = importlib.util.spec_from_file_location('modeling_epode', '/opt/keyframe-v12-20261106/hf17/modeling_epode.py')
ME = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(ME)
model = ME.EpodeForCausalLM.from_pretrained(a.hf, config=ME.EpodeConfig.from_pretrained(a.hf), torch_dtype=torch.bfloat16).cuda().eval()
for p in model.parameters(): p.requires_grad_(True)
M = '/opt/saga_chat/data/mix'


def chat_rows(files, n):
    rows = []
    for f in files:
        for l in open(f'{M}/{f}'):
            r = json.loads(l)
            if r.get('messages') and r['messages'][-1]['role'] == 'assistant': rows.append(r['messages'])
    R.shuffle(rows); out = []
    for msgs in rows:
        ids, mask = CF.render(K, msgs, enc)
        if 32 < len(ids) <= a.maxlen and sum(mask) > 8: out.append((ids, mask))
        if len(out) >= n: break
    return out


def plain_rows(texts, n):
    out = []
    for t in texts:
        ids = [0] + TOK.encode(t).ids
        ids = ids[:a.maxlen]
        if len(ids) > 64: out.append((ids, [0] + [1] * (len(ids) - 1)))
        if len(out) >= n: break
    return out


code_docs = [json.loads(l)['text'] for l in open('/opt/saga_chat/data/code6/docs.jsonl')] if os.path.exists('/opt/saga_chat/data/code6/docs.jsonl') else []
R.shuffle(code_docs)
rep = np.memmap('/opt/saga_chat/data/replay_saga.u32', dtype=np.uint32, mode='r'); starts = np.flatnonzero(np.asarray(rep[:40_000_000]) == 0)
gen = [TOK.decode(list(map(int, rep[s:min(s + a.maxlen, e)]))) for s, e in zip(starts[:-1:97], starts[1::97])][:a.n * 2]
PROBES = {
    'knowledge': chat_rows(['v5_distill_items_qa.sel.jsonl', 'v5_distill_items_scimcq.sel.jsonl'], a.n),
    'maths': chat_rows(['v8_n5_gsm.clean.jsonl', 'v8_n5_math.clean.jsonl'], a.n),
    'code': plain_rows(code_docs, a.n) if len(code_docs) >= a.n else chat_rows(['v7_n1code_pass.jsonl'], a.n),   # before the code push: tested KodCode replies
    'nli': chat_rows(['v5_distill_sem_nli.sel.jsonl'], a.n),
    'if': chat_rows(['v6_n3_ifhard.clean.jsonl'], a.n),
    'general': plain_rows(gen, a.n),
}
print('PROBES', {k: (len(v), sum(sum(m) for _, m in v)) for k, v in PROBES.items()}, flush=True)
moes = [(i, b.ffn) for i, b in enumerate(model.blocks) if b.is_moe]
E = moes[0][1].router.shape[0]; topk = model.config.moe_top_k


def batch_loss(ids, mask):
    x = torch.tensor([ids], device='cuda'); m = torch.tensor([mask[1:]], device='cuda', dtype=torch.float32)
    logits = model(input_ids=x[:, :-1], use_cache=False).logits.float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction='none').view_as(m)
    return (nll * m).sum(), m.sum()


def domain_attr(rows):
    """one pass: first-order expert attribution + per-module Fisher"""
    attr = torch.zeros(len(moes), E, dtype=torch.float64); cache = {}
    def fwd(li):
        def f(mod, inp, out):
            cache[li] = (inp[0].detach(), out)
            out.retain_grad()
        return f
    hs = [mod.register_forward_hook(fwd(k)) for k, (_, mod) in enumerate(moes)]
    fisher = {}; tot_tok = 0; tot_loss = 0.0
    for ids, mask in rows:
        model.zero_grad(set_to_none=True); cache.clear()
        loss, n = batch_loss(ids, mask); (loss / 1000.0).backward()
        tot_tok += n.item(); tot_loss += loss.item()
        with torch.no_grad():
            for k, (bi, mod) in enumerate(moes):
                xin, out = cache[k]; g = out.grad.reshape(-1, out.shape[-1]).float(); xx = xin.reshape(-1, xin.shape[-1])
                sc = torch.sigmoid(F.linear(xx.float(), mod.router.float()))
                idx = torch.topk(sc + mod.bias.float(), topk, dim=-1).indices
                w = sc.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
                flat = idx.reshape(-1); wf = w.reshape(-1); tok = torch.arange(xx.size(0), device=xx.device).repeat_interleave(topk)
                xb = xx.to(mod.w13.dtype)
                for e in flat.unique().tolist():
                    sel = flat == e; t = tok[sel]
                    h = F.linear(xb[t], mod.w13[e]); ga, gb = h.chunk(2, -1)
                    o = F.linear(F.silu(ga) * gb, mod.w2[e]).float()
                    attr[k, e] -= (wf[sel] * (o * g[t]).sum(-1)).sum().double().cpu() * 1000.0   # removal subtracts w*E(x): dL ~ -<dL/dy, w*E(x)>
            for name, p in model.named_parameters():
                if p.grad is None: continue
                g2 = p.grad.float() ** 2
                if name.endswith('ffn.w13') or name.endswith('ffn.w2'):
                    v = g2.flatten(1).sum(1).double().cpu()             # per routed expert
                else: v = g2.sum().double().cpu().view(1)
                fisher[name] = fisher.get(name, 0) + v
    for h in hs: h.remove()
    return attr, fisher, tot_loss / max(1, tot_tok)


@torch.no_grad()
def probe_loss(rows):
    s = n = 0.0
    for ids, mask in rows:
        l, k = batch_loss(ids, mask); s += l.item(); n += k.item()
    return s / n


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


res = dict(hf=a.hf, n_exp=E, top_k=topk, moe_blocks=[b for b, _ in moes], domains={})
t0 = time.time()
for dom, rows in PROBES.items():
    attr, fisher, base = domain_attr(rows)
    fx = {k: v.tolist() for k, v in fisher.items()}
    # check: real removal of the top-|attr| experts and of random ones
    flat = [(abs(attr[k, e].item()), k, e) for k in range(len(moes)) for e in range(E)]
    top = [x[1:] for x in sorted(flat, reverse=True)[:a.ablate]]
    rnd = R.sample([x[1:] for x in flat], a.ablate)
    sub = rows[:max(24, len(rows) // 4)]; base_sub = probe_loss(sub); checks = []
    for k, e in top + rnd:
        mod = moes[k][1]; old = mod.bias[e].item(); mod.bias[e] = -1e9
        dl = probe_loss(sub) - base_sub; mod.bias[e] = old
        checks.append(dict(block=moes[k][0], expert=e, attr=attr[k, e].item(), true_dloss=dl))
    rho = spearman([c['attr'] for c in checks], [c['true_dloss'] for c in checks])
    res['domains'][dom] = dict(base_loss=base, attr=attr.tolist(), fisher=fx, ablation=checks, spearman=rho)
    print('EXPMAP', dom, 'loss', round(base, 4), 'spearman(attr, real ablation)', round(rho, 3),
          'top', [(c['block'], c['expert'], round(c['true_dloss'], 4)) for c in checks[:3]], round(time.time() - t0), 's', flush=True)
json.dump(res, open(a.out, 'w'))
print('EXPMAP_DONE', a.out, round(time.time() - t0), 's', flush=True)
