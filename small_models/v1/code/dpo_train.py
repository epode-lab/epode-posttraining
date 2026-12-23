"""dpo_train.py CONFIG.json — preference optimisation (DPO, sigmoid loss) on on-policy pairs, with an SFT anchor.

Pairs jsonl: {"messages": context ending with a user turn, "chosen": text, "rejected": text, "rejected_stop": bool}.
The chosen reply is rendered with its end token (the model should stop there); a rejected reply that never stopped is rendered
WITHOUT an end token, so stopping is part of what the pair teaches.
loss = -log sigmoid(beta * [(logp(chosen) - ref(chosen)) - (logp(rejected) - ref(rejected))]) + sft_weight * CE(chosen) / token
Reference log-probabilities come from the starting model (frozen copy of the weights, computed once before training).
Optional replay: cfg.replay (a train.jsonl of rendered SFT rows) adds one SFT micro-batch per step (weight replay_weight)
so that general ability does not drift. Outputs like sft_train.py (log.jsonl, final/).
"""
import json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_train as T
import torch
import torch.nn.functional as F
from chat_render import Renderer

DEFAULTS = dict(lr=2e-6, beta=0.1, sft_weight=0.05, replay_weight=0.5, epochs=1, micro_bs=8, grad_accum=4, warmup_ratio=0.05,
                min_lr_ratio=0.1, weight_decay=0.0, max_grad_norm=1.0, beta1=0.9, beta2=0.95, eps=1e-8, router_lr_mult=0.1,
                seed=42, max_len=2048, log_every=5, max_steps=0)


def render_pair(R, p):
    ctx = R.prompt(p["messages"])
    c = R.enc(R.clean(p["chosen"])) + [R.END]
    r = R.enc(R.clean(p["rejected"]))[:512] + ([R.END] if p.get("rejected_stop", True) else [])
    return ctx, c, r


def batch_logp(model, seqs, dev):
    """seqs: list of (ctx, reply). Returns per-row summed log-prob of the reply tokens and their counts."""
    T_ = max(len(c) + len(r) for c, r in seqs)
    ids = torch.full((len(seqs), T_), T.PAD_ID, dtype=torch.long); att = torch.zeros_like(ids); lab = torch.full_like(ids, -100)
    for i, (c, r) in enumerate(seqs):
        x = c + r; ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1; lab[i, len(c):len(x)] = torch.tensor(r)
    ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    tgt = lab[:, 1:]; sel = tgt != -100
    lp = -F.cross_entropy(logits[:, :-1].float().transpose(1, 2), tgt.clamp(min=0), reduction="none") * sel
    return lp.sum(-1), sel.sum(-1)


def main(cfg_path):
    cfg = dict(DEFAULTS, **json.load(open(cfg_path))); out = cfg["out"]; os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    def log(d):
        d = dict(time=round(time.time(), 1), **d); logf.write(json.dumps(d) + "\n"); logf.flush(); print(json.dumps(d), flush=True)
    json.dump(cfg, open(os.path.join(out, "run_config.json"), "w"), indent=1)
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"]); dev = torch.device("cuda")
    R = Renderer(os.path.join(cfg["model_dir"], "tokenizer.json"))
    pairs = [render_pair(R, json.loads(l)) for l in open(cfg["pairs"])]
    pairs = [p for p in pairs if len(p[0]) + max(len(p[1]), len(p[2])) <= cfg["max_len"]]
    replay = T.load_rows(cfg["replay"], cfg["max_len"]) if cfg.get("replay") else []
    T.PAD_ID = R.EOT
    model = T.load_model(cfg["model_dir"], dev)
    model.eval(); ref = []
    with torch.no_grad():
        for s in range(0, len(pairs), 16):
            b = pairs[s:s + 16]
            lc, _ = batch_logp(model, [(c, ch) for c, ch, _ in b], dev); lr_, _ = batch_logp(model, [(c, rj) for c, _, rj in b], dev)
            ref += list(zip(lc.tolist(), lr_.tolist()))
    model.train()
    opt = torch.optim.AdamW(T.param_groups(model, cfg), lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), eps=cfg["eps"], fused=True)
    order = list(range(len(pairs))); per = cfg["micro_bs"] * cfg["grad_accum"]
    total = (len(pairs) // per) * cfg["epochs"]
    if cfg["max_steps"]:
        total = min(total, cfg["max_steps"])
    log(dict(event="start", pairs=len(pairs), steps=total, replay_rows=len(replay),
             ref_margin_mean=sum(a - b for a, b in ref) / max(1, len(ref))))
    step = 0; rb = None
    for ep in range(cfg["epochs"]):
        random.Random(cfg["seed"] + ep).shuffle(order)
        if replay:
            rb = T.make_batches(replay, cfg["micro_bs"], cfg["seed"], ep)
        for s in range(0, len(order) - per + 1, per):
            if step >= total:
                break
            lr = T.lr_at(step, total, cfg)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            tot = acc = sft = 0.0
            for m in range(cfg["grad_accum"]):
                idx = order[s + m * cfg["micro_bs"]: s + (m + 1) * cfg["micro_bs"]]
                lc, nc = batch_logp(model, [(pairs[i][0], pairs[i][1]) for i in idx], dev)
                lr_, _ = batch_logp(model, [(pairs[i][0], pairs[i][2]) for i in idx], dev)
                rc = torch.tensor([ref[i][0] for i in idx], device=dev); rr = torch.tensor([ref[i][1] for i in idx], device=dev)
                margin = (lc - rc) - (lr_ - rr)
                dpo = -F.logsigmoid(cfg["beta"] * margin).mean(); anchor = (-lc / nc.clamp(min=1)).mean()
                loss = (dpo + cfg["sft_weight"] * anchor) / cfg["grad_accum"]
                if rb:
                    b = rb[(step * cfg["grad_accum"] + m) % len(rb)]
                    ids, att, lab = T.collate(replay, b, dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ls, n = T.token_loss_sum(model, ids, att, lab)
                    loss = loss + cfg["replay_weight"] * (ls / max(1, n)) / cfg["grad_accum"]
                loss.backward()
                tot += float(dpo) / cfg["grad_accum"]; acc += float((margin > 0).float().mean()) / cfg["grad_accum"]; sft += float(anchor) / cfg["grad_accum"]
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"]))
            if not math.isfinite(gn):
                log(dict(event="nonfinite", step=step)); raise SystemExit(3)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % cfg["log_every"] == 0 or step == total:
                log(dict(event="step", step=step, dpo_loss=round(tot, 4), pref_acc=round(acc, 3), chosen_ce=round(sft, 4), lr=lr, gnorm=round(gn, 3)))
    T.save_hf(model, cfg["model_dir"], os.path.join(out, "final"))
    log(dict(event="done", step=step))


if __name__ == "__main__":
    main(sys.argv[1])
