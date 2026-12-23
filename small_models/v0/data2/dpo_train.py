#!/usr/bin/env python3
"""Preference optimization (DPO / length-normalized DPO / APO-zero) for native Epode models (Note/Verse/Canto).

Reuses chat33/preference_v1 (side packing, chunked fp32 softcapped log-probs, objectives with exact pair denominators).
Pairs jsonl: {"id", "messages": [...context ending with user], "chosen": str, "rejected": str, "kind": failure type}
Frozen reference = the initial policy (one no-grad pass, cached on GPU). Router weights and balancing biases are frozen.
Optimizer: AdamW (fp32 master), cosine-free linear decay with warmup. Output: <out>/final.pt + HF export in <out>/hf.
"""
import argparse, json, math, os, random, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path("/opt/epode_posttrain_upgrade_20261126")
REPO = Path("/opt/keyframe-v12-20261106")
sys.path[:0] = [str(REPO / "runs17/chat"), str(REPO), str(ROOT), str(ROOT / "chat33"),
                "/opt/omni-tide-20261102/source/kfv3", "/opt/omni-tide-20261102/source/ace"]
PY = "/opt/omni-tide-20261102/.venv/bin/python"


def codec(kind):
    if kind == "canto3b":
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base").encode_ordinary
        eot, end = 100257, 100265
        head = lambda r: [100264] + enc(r + "\n")
    elif kind == "saga7b":
        from tokenizers import Tokenizer
        payload = json.loads(Path("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json").read_text()); payload["added_tokens"] = []
        _t = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))
        enc = lambda s: _t.encode(s, add_special_tokens=False).ids if s else []
        eot, end = 0, 9
        head = lambda r: [{"system": 6, "user": 4, "assistant": 5}[r]] + enc("\n")
    else:
        from small_models.pack_native import native_encoder
        enc = native_encoder("/opt/keyframe-v12-20261106/tok/bpe49152.json")
        eot, end = 0, 9
        head = lambda r: [{"system": 6, "user": 4, "assistant": 5}[r]] + enc("\n")
    nl = enc("\n")

    def side(messages, answer):
        ids = [eot]
        for m in messages:
            ids += head(m["role"]) + enc(m["content"]) + [end] + nl
        ids += head("assistant")
        ctx = len(ids)
        body = enc(answer) + [end]
        ids += body
        mask = [0] * ctx + [1] * len(body)
        return {"ids": ids, "mask": mask, "count": len(body)}
    return side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--orig-hf", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objective", default="dpo", choices=["dpo", "apo_zero"])
    ap.add_argument("--lnorm", action="store_true", help="length-normalized log-ratios")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--pairs-per-step", type=int, default=32)
    ap.add_argument("--micro-pairs", type=int, default=int(os.environ.get("DPO_MICRO_PAIRS", "8")))  # 2 for Saga 7B on a shared GPU
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--train-only", default=None, help="regex on parameter names: only matching parameters are trained "
                    "(e.g. attention-only IF training to protect maths / code kept in the experts)")
    a = ap.parse_args()
    import torch
    import train_chat as native
    from chat33.contracts import NATIVE
    from chat33.preference_v1.native_adapter import pack_pair_sides, native_logps
    from chat33.preference_v1.objectives import ObjectiveConfig, preference_objective
    K, backend = native.K, native.backend
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "events.jsonl", "a", buffering=1)
    def emit(**kw):
        kw["t"] = time.time(); s = json.dumps(kw); log.write(s + "\n"); print(s, flush=True)
    torch.manual_seed(1234); random.seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = True
    backend.configure_performance(True); backend.enable_fa4()
    side = codec(a.kind)
    spec = NATIVE[a.kind]
    recs = []
    for l in open(a.pairs):
        p = json.loads(l)
        if not p["chosen"].strip() or not p["rejected"].strip() or p["chosen"].strip() == p["rejected"].strip():
            continue
        c, r = side(p["messages"], p["chosen"]), side(p["messages"], p["rejected"])
        if len(c["ids"]) > spec["seq"] + 1 or len(r["ids"]) > spec["seq"] + 1:
            continue
        recs.append({"chosen": c, "rejected": r, "pair_id": p["id"], "weight": 1.0})
    emit(event="pairs", n=len(recs))
    if a.kind in ("note05b", "verse1b"):
        from small_models import native_adapter as AD
        model, c, meta = AD.load_model(a.kind, a.init, str(REPO))
    else:
        model, c, meta = native.load(a.kind, a.init)
    for b in model.blocks:
        b.compile(dynamic=False)
    if a.train_only:  # freeze before the bf16 shadow is built: it registers grad hooks only for parameters that require grad
        import re as _re0
        _rx = _re0.compile(a.train_only)
        for n, p in model.named_parameters():
            if not _rx.search(n):
                p.requires_grad_(False)
    shadow = K.Shadow(model)
    cfg = ObjectiveConfig(objective=a.objective, beta=a.beta, sft_weight=a.sft_weight, preference_length_normalization=a.lnorm)
    moes = [b.ffn for b in model.blocks if b.is_moe]

    def run_batch(batch, grad):
        packed = pack_pair_sides(batch, a.kind)
        sums, counts = native_logps(model, c, native, packed)
        return sums.view(-1, 2), counts.view(-1, 2)

    # frozen reference pass (initial policy), cached
    ref = torch.zeros(len(recs), 2, device="cuda")
    model.eval()
    with torch.no_grad(), shadow.on(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(recs), a.micro_pairs):
            s, _ = run_batch(recs[i:i + a.micro_pairs], False)
            ref[i:i + len(s)] = s
            for m in moes:
                m.load.zero_()
    model.train()
    emit(event="reference_done")
    params = []
    import re as _re
    only = _re.compile(a.train_only) if a.train_only else None
    ntrain = nall = 0
    for n, p in model.named_parameters():
        nall += p.numel()
        if n.endswith("router") or (only is not None and not only.search(n)):
            p.requires_grad_(False)
        elif p.requires_grad:
            params.append(p); ntrain += p.numel()
    emit(event="trainable", params=ntrain, total=nall, regex=a.train_only)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, fused=True)
    order = list(range(len(recs)))
    steps = max(1, int(math.ceil(len(recs) * a.epochs / a.pairs_per_step)))
    warm = max(1, int(steps * a.warmup_frac))
    cursor = 0; rng = random.Random(7); rng.shuffle(order)
    for step in range(steps):
        lr = a.lr * min((step + 1) / warm, max(0.0, (steps - step) / max(1, steps - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = []
        for _ in range(a.pairs_per_step):
            if cursor >= len(order):
                rng.shuffle(order); cursor = 0
            idx.append(order[cursor]); cursor += 1
        stats = dict(loss=0.0, acc=0.0, margin=0.0, nll=0.0)
        with shadow.on(train=True), torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(0, len(idx), a.micro_pairs):
                ii = idx[j:j + a.micro_pairs]
                s, n = run_batch([recs[k] for k in ii], True)
                rr = ref[ii]
                res = preference_objective(s[:, 0], s[:, 1], rr[:, 0], rr[:, 1], n[:, 0].float(), n[:, 1].float(), cfg)
                (res["numerator"] / len(idx)).backward()
                stats["loss"] += float(res["numerator"]) / len(idx); stats["acc"] += float(res["correct_weight"]) / len(idx)
                stats["margin"] += float(res["margin"].sum()) / len(idx); stats["nll"] += float(res["chosen_nll_numerator"]) / len(idx)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        backend.clear_head_cache()
        with torch.no_grad():
            for m in moes:
                m.load.zero_()
        if step % 5 == 0 or step == steps - 1:
            emit(event="train", step=step, steps=steps, lr=lr, grad_norm=float(gn), **{k: round(v, 4) for k, v in stats.items()})
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": state, "cfg": meta["cfg"], "rope": meta.get("rope"), "kind": a.kind}, out / "final.pt")
    emit(event="saved")
    del model
    if a.kind == "canto3b":
        cmd = [PY, "/opt/epode_data2/code/data2/canto_tools.py", "export", str(out / "final.pt"), a.orig_hf, str(out / "hf")]
    else:
        cmd = [PY, "/opt/epode_data2/code/data2/export.py", str(out / "final.pt"), a.orig_hf, str(out / "hf")]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
