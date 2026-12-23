"""sft_train.py CONFIG.json — full-parameter SFT of an Epode model in its released Hugging Face format.

The model is loaded with the release modeling code and every fused / Triton / FP8 path switched off (the plain PyTorch
path is differentiable). Master weights are fp32, compute is bf16 autocast, AdamW (fused). The loss is the summed token
cross-entropy over supervised tokens (assistant content + its end token) divided by the number of supervised tokens in
the whole optimizer step, so every supervised token weighs the same whatever the response lengths.

Data: jsonl rows {"ids": [...], "mask": [...], "src": "..."} written by build_mix.py (already rendered with chat_render).
Micro-batches are built from length buckets (no packing), shuffled with the run seed.

Outputs in cfg.out: log.jsonl (one line per optimizer step + eval lines), ckpt_STEP/ (loadable HF folder, bf16) and
state_STEP.pt (optimizer + step, for resume), final/ at the end, run_config.json, env.json.
"""
import json, math, os, random, shutil, sys, time

for k in ("EPODE_FAST_GEN", "EPODE_FUSED_PREFILL", "EPODE_FUSED_ATTN", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED",
          "EPODE_MOE_GROUPED", "EPODE_MOE_TGROUPED", "EPODE_FP8", "EPODE_FP8_PREFILL"):
    os.environ[k] = "0"
# 12-20: SFT_MOE_GROUPED=1 keeps the routed experts on torch._grouped_mm (differentiable; two grouped GEMMs per MoE layer with
# GPU-side offsets) instead of the per-expert loop the plain path falls back to above 16,384 token-expert pairs per layer.
if os.environ.get("SFT_MOE_GROUPED", "0") == "1":
    os.environ["EPODE_MOE_GROUPED"] = "1"

import torch
import torch.nn.functional as F

DEFAULTS = dict(lr=3e-5, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01, max_grad_norm=1.0, epochs=1,
                micro_bs=8, grad_accum=4, warmup_ratio=0.03, min_lr_ratio=0.0, max_len=2048, seed=42,
                eval_every=100, save_every=0, max_steps=0, router_lr_mult=0.1, init_special=True, keep_ckpts=3,
                dev_rows=512, log_every=1, micro_tokens=0, compile=False, pad_id=0)
SPECIAL_INIT = {4: "User", 5: "Assistant", 6: "System"}   # role ids -> text whose mean embedding seeds the row; END 9 <- EOT 0
HF_FILES = ("config.json", "configuration_epode.py", "modeling_epode.py", "generation_config.json", "tokenizer.json")


def load_rows(path, max_len, limit=0):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if len(r["ids"]) > max_len or sum(r["mask"]) == 0:
                continue
            rows.append((r["ids"], r["mask"]))
            if limit and len(rows) >= limit:
                break
    return rows


def make_batches(rows, micro_bs, seed, epoch, max_tok=0):
    """Length-bucketed micro-batches: sort by length inside shuffled chunks, then shuffle the batches.
    max_tok > 0: fill each micro-batch up to max_tok padded tokens (rows x longest row), so short rows travel in large batches;
    otherwise a fixed micro_bs rows per batch."""
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(rows))); rng.shuffle(idx)
    chunk = (4096 if max_tok else micro_bs * 64); batches = []
    for i in range(0, len(idx), chunk):
        part = sorted(idx[i:i + chunk], key=lambda j: len(rows[j][0]))
        if not max_tok:
            batches += [part[k:k + micro_bs] for k in range(0, len(part), micro_bs)]
            continue
        cur = []
        for j in part:                                     # ascending length: the newest row is the longest of the batch
            if cur and (len(cur) + 1) * len(rows[j][0]) > max_tok:
                batches.append(cur); cur = []
            cur.append(j)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


PAD_ID = 0


def collate(rows, b, device):
    T = max(len(rows[j][0]) for j in b)
    ids = torch.full((len(b), T), PAD_ID, dtype=torch.long); att = torch.zeros(len(b), T, dtype=torch.long)
    lab = torch.full((len(b), T), -100, dtype=torch.long)
    for r, j in enumerate(b):
        x, m = rows[j]
        ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
        lab[r, :len(x)] = torch.where(torch.tensor(m) > 0, torch.tensor(x), torch.tensor(-100))
    return ids.to(device), att.to(device), lab.to(device)


FWD = None      # the compiled forward when cfg.compile is on (same weights as the model)


def token_loss_sum(model, ids, att, lab):
    model = FWD if (FWD is not None and model.training) else model
    """Summed CE over supervised targets (label of position t+1 predicted at t) and their count."""
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    tgt = lab[:, 1:]
    sel = tgt != -100
    lg = logits[:, :-1][sel]
    return F.cross_entropy(lg.float(), tgt[sel], reduction="sum"), int(sel.sum())


def load_model(model_dir, device):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32)
    return m.to(device)


def init_special_rows(model, tok_json, log):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tok_json)
    E = model.get_input_embeddings().weight
    with torch.no_grad():
        before = {i: float(E[i].norm()) for i in list(SPECIAL_INIT) + [9, 0]}
        typical = float(E[1000:5000].norm(dim=-1).mean())
        for i, word in SPECIAL_INIT.items():
            ids = t.encode(word, add_special_tokens=False).ids
            E[i] = E[ids].mean(0)
        E[9] = E[0]
    log(dict(event="init_special", norms_before=before, typical_norm=typical,
             norms_after={i: float(E[i].norm()) for i in before}))


def param_groups(model, cfg):
    decay, no_decay, router = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".router"):
            router.append(p)
        elif p.ndim < 2 or "norm" in n or n.endswith(".lam") or "emb" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return [dict(params=decay, weight_decay=cfg["weight_decay"], lr_mult=1.0),
            dict(params=no_decay, weight_decay=0.0, lr_mult=1.0),
            dict(params=router, weight_decay=0.0, lr_mult=cfg["router_lr_mult"])]


def lr_at(step, total, cfg):
    warm = max(1, int(total * cfg["warmup_ratio"]))
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    lo = cfg["min_lr_ratio"]
    return cfg["lr"] * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


@torch.no_grad()
def evaluate(model, rows, cfg, device):
    """Dev loss per supervised token, plus routing statistics of every MoE layer on the dev inputs."""
    model.eval()
    stats = {}
    hooks = []
    for li, blk in enumerate(model.model.blocks if hasattr(model, "model") else model.blocks):
        moe = getattr(blk, "mlp", None) or getattr(blk, "ffn", None)
        if moe is None or not hasattr(moe, "router"):
            continue
        def pre(mod, args, li=li):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            sc = torch.sigmoid(F.linear(x, mod.router.float()))
            idx = torch.topk(sc + mod.bias.float(), mod.c.moe_top_k, dim=-1).indices
            cnt = torch.bincount(idx.reshape(-1), minlength=mod.c.n_exp).float()
            p = sc / sc.sum(-1, keepdim=True)
            ent = float(-(p * (p + 1e-9).log()).sum(-1).mean())
            s = stats.setdefault(li, [torch.zeros_like(cnt), 0.0, 0])
            s[0] += cnt; s[1] += ent; s[2] += 1
        hooks.append(moe.register_forward_pre_hook(pre))
    tot, n = 0.0, 0
    for b in make_batches(rows, cfg["micro_bs"], 0, 0, cfg["micro_tokens"]):
        ids, att, lab = collate(rows, b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ls, k = token_loss_sum(model, ids, att, lab)
        tot += float(ls); n += k
    for h in hooks:
        h.remove()
    model.train()
    moe = {}
    for li, (cnt, ent, k) in stats.items():
        load = cnt / cnt.sum()
        moe[li] = dict(load_cv=round(float(load.std() / load.mean()), 4), max_load=round(float(load.max() * len(load)), 3),
                       dead=int((cnt == 0).sum()), router_entropy=round(ent / k, 4))
    return tot / max(1, n), n, moe


def save_dtype(name, t):
    """Same dtype layout as the release files: big matrices bf16; norms, lam, router and router bias fp32."""
    return torch.float32 if (t.ndim < 2 or name.endswith(".router")) else torch.bfloat16


def save_hf(model, src_dir, out, extra_tok_cfg=True):
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    sd = {k: v.detach().to(save_dtype(k, v)).contiguous().cpu() for k, v in model.state_dict().items()}
    seen = {}
    for k in list(sd):                                       # tied weights: keep one copy, like the release files
        p = sd[k].data_ptr()
        if p in seen:
            sd.pop(k)
        else:
            seen[p] = k
    save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    for f in HF_FILES:
        if os.path.exists(os.path.join(src_dir, f)):
            shutil.copy(os.path.join(src_dir, f), out)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from chat_render import Renderer
    R = Renderer(os.path.join(src_dir, "tokenizer.json"))
    gc = os.path.join(out, "generation_config.json")              # chat model: stop at the end-of-turn token or end-of-text
    g = json.load(open(gc)) if os.path.exists(gc) else {}
    g.update(eos_token_id=R.stop_ids, pad_token_id=R.EOT, bos_token_id=R.EOT); json.dump(g, open(gc, "w"), indent=1)
    tc = json.load(open(os.path.join(src_dir, "tokenizer_config.json")))
    if extra_tok_cfg:
        tc["chat_template"] = R.jinja
    json.dump(tc, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)


def main(cfg_path, resume=None):
    cfg = dict(DEFAULTS, **json.load(open(cfg_path)))
    out = cfg["out"]; os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    def log(d):
        d = dict(time=round(time.time(), 1), **d); logf.write(json.dumps(d) + "\n"); logf.flush(); print(json.dumps(d), flush=True)
    json.dump(cfg, open(os.path.join(out, "run_config.json"), "w"), indent=1)
    json.dump(dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   cap=torch.cuda.get_device_capability(), argv=sys.argv), open(os.path.join(out, "env.json"), "w"), indent=1)
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    dev = torch.device("cuda")
    train = load_rows(cfg["train"], cfg["max_len"])
    dev_rows = load_rows(cfg["dev"], cfg["max_len"], cfg["dev_rows"]) if cfg.get("dev") else []
    global PAD_ID, FWD
    PAD_ID = cfg["pad_id"]
    model = load_model(cfg["model_dir"], dev); model.train()
    if cfg["compile"]:
        if os.environ.get('SFT_MOE_GROUPED', '0') == '1':                 # torch._grouped_mm is not traceable: run every MoE layer
            for mod in model.modules():                                    # eagerly, the rest of the model stays compiled
                if type(mod).__name__ == 'MoE':
                    mod.forward = torch.compiler.disable(mod.forward)
        FWD = torch.compile(model, dynamic=True)                  # 2.3x on the plain path (compile_test.py), same weights
    if cfg["init_special"] and not resume:
        init_special_rows(model, os.path.join(cfg["model_dir"], "tokenizer.json"), log)
    groups = param_groups(model, cfg)
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), eps=cfg["eps"], fused=True)
    per_epoch = len(make_batches(train, cfg["micro_bs"], cfg["seed"], 0, cfg["micro_tokens"])) // cfg["grad_accum"]
    total = per_epoch * cfg["epochs"]
    if cfg["max_steps"]:
        total = min(total, cfg["max_steps"])
    step = 0
    if resume:
        st = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
        log(dict(event="resume", path=resume, step=step))
    log(dict(event="start", train_rows=len(train), dev_rows=len(dev_rows), steps=total, per_epoch=per_epoch,
             sup_tokens=sum(sum(m) for _, m in train), all_tokens=sum(len(x) for x, _ in train),
             params=sum(p.numel() for p in model.parameters())))
    if dev_rows and step == 0:
        dl, dn, moe = evaluate(model, dev_rows, cfg, dev)
        log(dict(event="eval", step=0, dev_loss=round(dl, 5), dev_sup_tokens=dn, moe=moe))
    torch.cuda.reset_peak_memory_stats()
    saved = []
    while step < total:
        ep = step // per_epoch
        batches = make_batches(train, cfg["micro_bs"], cfg["seed"], ep, cfg["micro_tokens"])
        k0 = (step % per_epoch) * cfg["grad_accum"]
        for k in range(k0, per_epoch * cfg["grad_accum"], cfg["grad_accum"]):
            if step >= total:
                break
            t0 = time.time(); group = batches[k:k + cfg["grad_accum"]]
            nsup = sum(sum(sum(train[j][1]) for j in b) for b in group)
            nall = sum(sum(len(train[j][0]) for j in b) for b in group)
            lr = lr_at(step, total, cfg)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            tot = 0.0
            for b in group:
                ids, att, lab = collate(train, b, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ls, _ = token_loss_sum(model, ids, att, lab)
                (ls / nsup).backward(); tot += float(ls)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"]))
            if not math.isfinite(gn) or not math.isfinite(tot):
                log(dict(event="nonfinite", step=step, gnorm=gn, loss=tot)); raise SystemExit(3)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            torch.cuda.synchronize(); dt = time.time() - t0
            if step % cfg["log_every"] == 0 or step == total:
                log(dict(event="step", step=step, loss=round(tot / nsup, 5), lr=lr, gnorm=round(gn, 4), sup_tokens=nsup,
                         nonpad_tokens=nall, tok_s=round(nall / dt), sup_tok_s=round(nsup / dt), step_s=round(dt, 3),
                         peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                         peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2)))
            if dev_rows and (step % cfg["eval_every"] == 0 or step == total):
                dl, dn, moe = evaluate(model, dev_rows, cfg, dev)
                log(dict(event="eval", step=step, dev_loss=round(dl, 5), dev_sup_tokens=dn, moe=moe))
            if cfg["save_every"] and step % cfg["save_every"] == 0 and step < total:
                p = os.path.join(out, f"ckpt_{step}"); save_hf(model, cfg["model_dir"], p)
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step), os.path.join(out, f"state_{step}.pt"))
                saved.append(step); log(dict(event="save", step=step, path=p))
                while len(saved) > cfg["keep_ckpts"]:
                    old = saved.pop(0)
                    shutil.rmtree(os.path.join(out, f"ckpt_{old}"), ignore_errors=True)
                    os.remove(os.path.join(out, f"state_{old}.pt"))
                    log(dict(event="delete_old_ckpt", step=old))
    save_hf(model, cfg["model_dir"], os.path.join(out, "final"))
    log(dict(event="done", step=step, path=os.path.join(out, "final")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
