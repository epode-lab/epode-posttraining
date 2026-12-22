#!/usr/bin/env python3
"""bench_flex.py (A40, one GPU, 2026-12-09): FlexAttention patch vs the port's masked SDPA, on real v3 sequences.
Correctness: the same right-padded batch through both paths; max / mean |diff| of the final hidden states on real tokens and of the
loss. Speed: forward + backward (gradients into the attention / MLP projections, as LoRA would) for a long batch (1 x ~4096) and a
short batch (8 x ~480), 5 timed reps after 2 warm-ups each."""
import json, random, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model"); sys.path.insert(0, "/opt/tmp/chat_en")
from flag_eval_build import build
import modeling_epode as ME
import flex_patch
m = build("/opt/flag_eval/ckpt/saga_instruct.pt", "/opt/flag_eval/saga_kf7b65.json"); c = m.config
for n, p in m.named_parameters(): p.requires_grad_(n.endswith(("wqg.weight", "wo.weight", "w13.weight")) and ".experts" not in n)
data = json.load(open("/opt/tmp/chat_en/sft_v3.json")); random.Random(0).shuffle(data)
longs = [x for x in data if 3500 <= len(x["ids"]) <= 4096][:3]; shorts = [x for x in data if 400 <= len(x["ids"]) <= 520][:40]
INV = ME._rope(c, c.rope_theta, "cuda"); INV_G = ME._rope(c, c.rope_theta_global or c.rope_theta, "cuda")


def run(batch, T):
    ids = torch.tensor([x["ids"] + [0] * (T - len(x["ids"])) for x in batch], device="cuda")
    msk = torch.tensor([x["mask"] + [0] * (T - len(x["mask"])) for x in batch], device="cuda")[:, 1:].bool()
    B = ids.size(0); pos = torch.arange(T, device="cuda")[None].expand(B, T); mg, ml = m._masks(None, B, T, 0, ids.device)
    x = m.emb(ids).float() * (c.d ** .5); v1 = None
    for b in m.blocks: x, v1 = b(x, pos, INV_G if b.is_global else INV, mg if b.is_global else ml, v1, None)
    h = m.norm(x)
    z = F.linear(h[:, :-1][msk].to(m.head.weight.dtype), m.head.weight)
    loss = F.cross_entropy(c.softcap * torch.tanh(z.float() / c.softcap), ids[:, 1:][msk])
    return h, loss


def timed(batch, T, reps=5):
    for i in range(2 + reps):
        if i == 2: torch.cuda.synchronize(); t0 = time.time()
        _, l = run(batch, T); l.backward(); m.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); dt = (time.time() - t0) / reps
    return dt, sum(len(x["ids"]) for x in batch) / dt


res = {}
for name, batch in (("long", longs[:1]), ("short", shorts[:8])):
    T0 = max(len(x["ids"]) for x in batch); T = flex_patch.pad_len(T0)
    with torch.no_grad():
        h_ref, l_ref = run(batch, T)
    dt_ref, tps_ref = timed(batch, T)
    flex_patch.patch(m)
    with torch.no_grad():
        h_fx, l_fx = run(batch, T)
    dt_fx, tps_fx = timed(batch, T)
    for b in m.blocks: b.attn.forward = b.attn._orig_forward; del b.attn._orig_forward   # unpatch for the next case
    real = torch.zeros(h_ref.shape[:2], dtype=torch.bool, device="cuda")
    for j, x in enumerate(batch): real[j, :len(x["ids"])] = True
    d = (h_ref.float() - h_fx.float()).abs()[real]
    res[name] = dict(T=T, sdpa_tok_s=round(tps_ref), flex_tok_s=round(tps_fx), speedup=round(tps_fx / tps_ref, 2),
                     hidden_maxdiff=round(d.max().item(), 4), hidden_meandiff=round(d.mean().item(), 6), loss_sdpa=round(l_ref.item(), 5), loss_flex=round(l_fx.item(), 5))
    print("FLEX", name, json.dumps(res[name]), flush=True)
