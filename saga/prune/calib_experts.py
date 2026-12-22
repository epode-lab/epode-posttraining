"""Expert importance for MoE pruning of Saga 7B (2026-11-28; goal: fewer total parameters,
judged mainly on avg8 / MMLU). Runs the HF port of a checkpoint (/opt/vllm-venv or the omni venv with transformers) over
calibration rows from a pack_sft.py directory (rows.bin uint32 [N, seq+1]) and records, per MoE layer and expert:
  freq  = how often the expert is in the token's top-k
  gate  = sum of its renormalised routing weights
  reap  = sum over routed tokens of weight * ||expert(x)||_2   (router-weighted output contribution, as in REAP pruning)
The routing is recomputed from the MoE input exactly as the model does it: sigmoid(x W_r^T), top-k on score + bias, weights =
selected scores renormalised.
usage: calib_experts.py HF_DIR PACK_DIR OUT.json [--rows 270] [--seq 4096]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument('hf'); ap.add_argument('pack'); ap.add_argument('out')
ap.add_argument('--rows', type=int, default=270); ap.add_argument('--seq', type=int, default=4096); a = ap.parse_args()
import importlib.util   # the exports carry no auto_map (vLLM loads them through the plugin): use the HF port module directly
_sp = importlib.util.spec_from_file_location('modeling_epode', '/opt/keyframe-v12-20261106/hf17/modeling_epode.py')
ME = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(ME)
cfg = ME.EpodeConfig.from_pretrained(a.hf)
model = ME.EpodeForCausalLM.from_pretrained(a.hf, config=cfg, torch_dtype=torch.bfloat16).cuda().eval()
moes = [(n, m) for n, m in model.named_modules() if hasattr(m, 'router') and hasattr(m, 'w13')]
k = model.config.moe_top_k if hasattr(model.config, 'moe_top_k') else model.config.top_k
E = moes[0][1].router.shape[0]
stats = {n: dict(freq=torch.zeros(E, dtype=torch.float64), gate=torch.zeros(E, dtype=torch.float64),
                 reap=torch.zeros(E, dtype=torch.float64)) for n, _ in moes}


def hook(name):
    def f(mod, inp):
        x = inp[0].reshape(-1, inp[0].shape[-1])
        scores = torch.sigmoid(F.linear(x.float(), mod.router.float()))
        idx = torch.topk(scores + mod.bias.float(), k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        st = stats[name]; flat = idx.reshape(-1); wf = w.reshape(-1)
        st['freq'] += torch.bincount(flat, minlength=E).double().cpu()
        st['gate'] += torch.zeros(E, device=x.device, dtype=torch.float64).index_add_(0, flat, wf.double()).cpu()
        tok = torch.arange(x.size(0), device=x.device).repeat_interleave(k)
        xb = x.to(mod.w13.dtype)
        for e in range(E):
            sel = flat == e
            if not sel.any(): continue
            t = tok[sel]; we = wf[sel]
            h = F.linear(xb[t], mod.w13[e]); g, u = h.chunk(2, -1)
            o = F.linear(F.silu(g) * u, mod.w2[e]).float()
            st['reap'][e] += (we * o.norm(dim=-1)).sum().double().cpu()
    return f


for n, m in moes: m.register_forward_pre_hook(hook(n))
m = json.load(open(os.path.join(a.pack, 'meta.json'))); seq = m['seq']
rows = np.memmap(os.path.join(a.pack, 'rows.bin'), dtype=np.uint32, mode='r', shape=(m['rows'], seq + 1))
t0 = time.time(); ntok = 0
with torch.no_grad():
    for i in range(min(a.rows, m['rows'])):
        ids = torch.from_numpy(rows[i, :a.seq].astype(np.int64))[None].cuda()
        model(input_ids=ids, use_cache=False); ntok += ids.numel()
        if i % 50 == 0: print('CALIB', i, ntok, round(time.time() - t0), flush=True)
out = {n: {kk: v.tolist() for kk, v in st.items()} for n, st in stats.items()}
json.dump(dict(hf=a.hf, pack=a.pack, tokens=ntok, top_k=k, n_exp=E, layers=out), open(a.out, 'w'))
print('CALIB_DONE', len(moes), 'moe layers', ntok, 'tokens', round(time.time() - t0), 's', flush=True)
