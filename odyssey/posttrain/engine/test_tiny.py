#!/usr/bin/env python3
"""test_tiny.py [cpu|cuda]: end-to-end checks of the post-training engines on a tiny random Epode model (same model class as Odyssey: dense
layers, routed experts with top-2 routing and a shared expert, local window + global layers, value residual, tied head). Seconds on a CPU.

 1. full-parameter gradient (all groups incl. routed experts and routers) against the stock model's autograd, weighted loss, right padding
 2. expert_k: the gradient of the K busiest experts equals the same rows of the full gradient (after reorder_experts)
 3. LCEngine: layer recomputation gives the same gradient as the tape; with the length-aware query factor the gradient matches autograd
    through the inference code (config.global_logn_base); "gattn" trains only the global attention weights
 4. optimizer: 30 full-parameter AdamW steps on one batch lower the loss; expert_k steps change only the first K experts of each layer
 5. delta_state / load_delta: saving the trained tensors, restoring the base and loading the delta reproduces the trained logits (full
    parameters with reordered experts, and expert slices)
Prints one line per check and TEST_TINY ALL OK / FAILED."""
import copy, os, sys
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
for k in ("EPODE_MOE_GROUPED", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_FAST_GEN", "FT_COMPILE"): os.environ[k] = "0"
os.environ["EPODE_MOE_BMM_MAX"] = "1000000000"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.environ.get("EPODE_MODEL_DIR", "/opt/flag_eval/model_np2"), HERE]
import torch
from modeling_epode import EpodeConfig, EpodeForCausalLM
from pt_engine import PTEngine, group_of
from pt_lc_engine import LCEngine
from pt_opt import CompactAdamW
torch.manual_seed(0); ok_all = True
ALL = ("attn", "norm", "shared", "dense", "emb", "router", "experts")


def make(logn=0):
    torch.manual_seed(0); old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        c = EpodeConfig(vocab_size=512, d=64, n_layer=6, n_head=4, n_kv=2, head_dim=16, n_dense=1, dense_ff=128, n_exp=8, moe_top_k=2, exp_ff=32, shared_ff=48, seq=256, window=32,
                        global_every=2, rope_theta=1e4, rope_theta_global=1e5, softcap=30.0)
        if logn: c.global_logn_base = logn
        m = EpodeForCausalLM(c).to(dev)
    finally: torch.set_default_dtype(old)
    g = torch.Generator().manual_seed(123)
    for n, p in m.named_parameters():
        if p.dim() < 2 or n.endswith("router"): p.data = p.data.float()
        if n.endswith(("ffn.w13", "ffn.w2", "router")):                    # the port creates these with torch.empty (they always come from a checkpoint)
            p.data = (torch.randn(p.shape, generator=g) * (0.3 if n.endswith("router") else 0.08)).to(p.device, p.dtype)
        if p.dim() == 1: p.data = (1.0 + 0.2 * torch.randn(p.shape, generator=g)).clamp(min=0.3).to(p.device, p.dtype)   # norm weights away from 1, like a trained model
    for n, b in m.named_buffers():
        if n.endswith("ffn.bias"): b.data = torch.zeros_like(b.data).float()
    assert all(torch.isfinite(p.float()).all() for p in m.parameters())
    return m.train()


def batch(B=3, T=128, seed=1):
    g = torch.Generator().manual_seed(seed); x = torch.randint(32, 512, (B, T), generator=g).to(dev); x[:, 0] = 0
    w = (torch.rand(B, T - 1, generator=g) < 0.5).float().to(dev); w[:, : T // 4] = 0; w[0, T // 2:] = 0; x[0, T // 2 + 1:] = 0
    return x, w


def autograd(m, x, w, train):
    for n, p in m.named_parameters(): p.requires_grad_(group_of(n) in train); p.grad = None
    lg = m(x).logits
    nll = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1), reduction="none")
    ls = (nll * w.reshape(-1)).sum() / w.sum(); ls.backward()
    ref = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}
    for p in m.parameters(): p.grad = None; p.requires_grad_(False)
    return float(ls), ref


def cos(a, b):
    a, b = a.float().flatten(), b.float().flatten(); return float(a @ b / (a.norm() * b.norm() + 1e-30))


def report(name, good, detail):
    global ok_all; ok_all &= bool(good); print(("OK   " if good else "FAIL ") + name + ": " + detail, flush=True)


# 1. full-parameter gradient against autograd
m = make(); x, w = batch(); ls, ref = autograd(m, x, w, ALL)
eng = PTEngine(m, ALL); lf, nsup = eng.step(x, w)
per = {}
for n, p in eng.named: per.setdefault(group_of(n), []).append(cos(ref[n], p.grad))
worst = {k: round(min(v), 5) for k, v in per.items()}
report("1 full-parameter gradient vs autograd", abs(ls - lf) < 2e-2 and min(worst.values()) > 0.98 and nsup == int(w.sum()), f"loss {ls:.4f} / {lf:.4f}, worst cosine per group {worst}")
full = {n: p.grad.float().clone() for n, p in eng.named}; eng.zero_grads()

# 2. expert_k slices after reordering
m2 = make(); e0 = PTEngine(m2, ALL); e0.reorder_experts(batch(4, 128, 9)[0]); e0.zero_grads(); perm = e0.perm
e0.step(x, w); fullr = {n: p.grad.float().clone() for n, p in e0.named}; e0.zero_grads()
for p in m2.parameters(): p.grad = None
ek = PTEngine(m2, ("attn", "norm", "shared", "dense", "emb"), expert_k=3); ek.perm = perm; ek.step(x, w)
cs = [cos(fullr[n[:-7]][:3], p.grad) for n, p in ek.named if n.endswith("::slice")]; ct = [cos(fullr[n], p.grad) for n, p in ek.named if not n.endswith("::slice")]
report("2 expert_k slice gradient = rows of the full gradient", min(cs) > 0.9999 and min(ct) > 0.9999, f"{len(cs)} slices, worst cosine {min(cs):.6f}; trunk worst {min(ct):.6f}; trained {ek.n_train} of {e0.n_train} parameters")

# 3. LCEngine: recomputation, length-aware query factor, gattn
m3 = make(logn=64); x3, w3 = batch(2, 256, 3); ls3, ref3 = autograd(m3, x3, w3, ALL)
a = LCEngine(m3, ALL, logn_base=64, recompute=False); la, _ = a.step(x3, w3); ga = {n: p.grad.float().clone() for n, p in a.named}; a.zero_grads()
b = LCEngine(m3, ALL, logn_base=64, recompute=True); lb, _ = b.step(x3, w3); gb = {n: p.grad.float().clone() for n, p in b.named}; b.zero_grads()
c1 = min(cos(ga[n], gb[n]) for n in ga); c2 = min(cos(ref3[n], ga[n]) for n in ga if ref3[n].abs().sum() > 0)
report("3a recomputation = tape", c1 > 0.99999 and abs(la - lb) < 1e-5 and b.last["recompute"], f"worst cosine {c1:.7f}, loss {la:.5f} / {lb:.5f}")
report("3b query factor: engine vs autograd through the inference code", c2 > 0.98 and abs(ls3 - la) < 2e-2, f"worst cosine {c2:.5f}, loss {ls3:.4f} / {la:.4f}")
m3b = make(); ln, _ = LCEngine(m3b, ALL, logn_base=0).step(x3, w3, backward=False)
report("3c the factor changes the loss beyond the base length only", abs(ln - la) > 1e-4 and abs(LCEngine(m3, ALL, logn_base=64).step(x3[:, :64], None, backward=False)[0] - LCEngine(m3b, ALL).step(x3[:, :64], None, backward=False)[0]) < 1e-6, f"T=256 loss {ln:.5f} without, {la:.5f} with; identical at T=64")
for p in m3.parameters(): p.grad = None
g = LCEngine(m3, ("gattn",), logn_base=64, recompute=True); g.step(x3, w3); names = [n for n, _ in g.named]
cg = min(cos(ga[n], p.grad) for n, p in g.named)
report("3d gattn trains the global attention only", cg > 0.99999 and all(".attn." in n for n in names) and g.low == 1, f"{len(names)} tensors, lowest layer {g.low}, worst cosine {cg:.7f}")

# 4. optimizer steps
m4 = make(); e4 = PTEngine(m4, ALL); e4.reorder_experts(batch(4, 128, 9)[0]); e4.zero_grads(); base4 = e4.delta_state(); x4, w4 = batch(4, 128, 5)
opt = CompactAdamW(m4, lr=3e-3, betas=(0.9, 0.95), named=e4.named); l0 = e4.step(x4, w4, backward=False)[0]
for _ in range(30): e4.step(x4, w4); opt.step(clip=1.0)
l1 = e4.step(x4, w4, backward=False)[0]
report("4a 30 full-parameter steps lower the loss", l1 < l0 - 0.5, f"{l0:.4f} -> {l1:.4f}")
with torch.no_grad(): trained_logits = m4(x4).logits.float().clone()
d4 = e4.delta_state(); e4.load_delta(base4)
with torch.no_grad(): back = float((m4(x4).logits.float() - trained_logits).abs().max())
e4.load_delta(d4)
with torch.no_grad(): again = float((m4(x4).logits.float() - trained_logits).abs().max())
report("5a full-parameter delta round trip (reordered experts)", back > 1e-2 and again == 0.0, f"base differs by {back:.3f}, reloaded delta differs by {again:.1e}; {len(d4)} tensors")
m5 = make(); e5a = PTEngine(m5, ALL); e5a.reorder_experts(batch(4, 128, 9)[0]); e5a.zero_grads()
for p in m5.parameters(): p.grad = None
e5 = PTEngine(m5, ("attn", "norm", "shared", "dense", "emb"), expert_k=3); e5.perm = e5a.perm; base5 = e5.delta_state(); w13_0 = [b.ffn.w13.data.float().clone() for b in e5.moe]
o5 = CompactAdamW(m5, lr=3e-3, betas=(0.9, 0.95), named=e5.named); l0 = e5.step(x4, w4, backward=False)[0]
for _ in range(30): e5.step(x4, w4); o5.step(clip=1.0)
l1 = e5.step(x4, w4, backward=False)[0]
ch = [float((b.ffn.w13.data.float() - w0)[:3].abs().max()) for b, w0 in zip(e5.moe, w13_0)]; un = [float((b.ffn.w13.data.float() - w0)[3:].abs().max()) for b, w0 in zip(e5.moe, w13_0)]
report("4b expert_k steps change only the first K experts", l1 < l0 - 0.3 and min(ch) > 0 and max(un) == 0.0, f"loss {l0:.4f} -> {l1:.4f}; trained rows changed by >= {min(ch):.4f}, other rows by {max(un):.1e}")
with torch.no_grad(): t5 = m5(x4).logits.float().clone()
d5 = e5.delta_state(); e5.load_delta(base5)
with torch.no_grad(): back = float((m5(x4).logits.float() - t5).abs().max())
e5.load_delta(d5)
with torch.no_grad(): again = float((m5(x4).logits.float() - t5).abs().max())
report("5b expert-slice delta round trip", back > 1e-2 and again == 0.0, f"base differs by {back:.3f}, reloaded delta differs by {again:.1e}; slice keys {sum(k.endswith('::slice') for k in d5)}")
print("TEST_TINY ALL OK" if ok_all else "TEST_TINY FAILED")
