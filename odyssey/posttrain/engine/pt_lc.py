#!/usr/bin/env python3
"""pt_lc.py: long-context continued training of Odyssey 15B on one GPU (runner kind "lcpt"), with LCEngine (pt_lc_engine.py).

Config (json in /data/pt/queue):
  {"name": "...", "kind": "lcpt", "groups": "attn,norm,shared,dense,emb" | "gattn", "logn": 4096, "lr": 5e-6, "steps": 200, "step_tokens": 65536,
   "sources": [{"name": "books", "kind": "doc", "store": "/data/pt/lcdata/data/docs/gutenberg_en", "T": 32768, "min_len": 8192, "share": 0.3},
               {"name": "chat", "kind": "chat", "path": "/data/pt/mix/sft_teacher_v1/train.jsonl", "max_len": 2048, "micro_tokens": 11000, "share": 0.4}],
   "dev": [{"name": "books", "store": "...", "T": 32768, "rows": 6}], "dev_every": 50, "save_every": 100 (checkpoint for resuming after a crash),
   "longctx": {...lx_task settings: evaluated after training with the same logn...}}
  or a probe (no weight changes): {"kind": "lcpt", "probe": {"lengths": [4096, 8192, 16384, 32768, 65536, 131072], "store": "..."}}

Data
  doc sources are docstores (lcdata/lc_common.py): <tag>.u16 token ids of all documents + <tag>.idx.npy offsets. A row is one piece of one
  document: [EOT] + the first T-1 tokens, then the following pieces of T tokens (no EOT: the text continues), each cut to a multiple of 256
  tokens and used only if it has at least min_len tokens. Every 200th document is held out for the dev loss. All targets of a row count.
  chat sources are the rendered SFT rows of pt_sft.py (reply tokens count); they keep the chat behaviour while long rows are trained.
  An optimizer step takes micro-batches from the sources in proportion to their shares (in processed tokens) until step_tokens tokens are
  reached. Its loss is the share-weighted sum of each source's mean loss per supervised token, so a source with few supervised tokens per row
  (a long document followed by a short answer) still gets its share of the gradient.
Dev loss by position: mean next-token loss of held-out rows in the ranges 0-1K, 1-2K, 2-4K, 4-8K, ... ("dev"), and the same targets scored
with only 4K-8K tokens of context ("dev_short_context", at the start and the end). dev below dev_short_context = the model gains from the
context beyond 8K; dev above it = long context hurts (what an untrained model shows beyond its trained length). No generation, no prompt format."""
import glob, json, math, os, random, time
import numpy as np, torch
import pt_sft
from pt_lc_engine import LCEngine
from pt_opt import CompactAdamW

DEFAULTS = dict(groups="attn,norm,shared,dense,emb", lr=5e-6, lr_mult={}, warmup_steps=10, min_lr_ratio=0.1, steps=100, step_tokens=65536, seed=1222, clip=1.0,
                weight_decay=0.0, beta1=0.9, beta2=0.95, logn=4096, recompute="auto", ckpt="auto", loss_chunk=4096, log_every=5, dev_every=0, save_every=100, sources=[], dev=[])
EDGES = [0, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
HOLD = 200


class DocStore:
    """Rows from a docstore directory (every finished tag). split 'train' skips every HOLD-th document, 'dev' uses only those, 'all' uses
    every document (stores that are held out as a whole, e.g. the books of the benchmark haystack shard)."""

    def __init__(s, store, T, min_len=4096, split="train", seed=0, limit=0):
        s.T = T; s.maps = []; rows = []; gi = 0
        for p in sorted(glob.glob(f"{store}/*.DONE")):
            tag = p[:-5]; offs = np.load(tag + ".idx.npy")
            if offs[-1] == 0: continue
            s.maps.append(np.memmap(tag + ".u16", dtype=np.uint16, mode="r")); mi = len(s.maps) - 1
            for j in range(len(offs) - 1):
                gi += 1
                if split != "all" and (gi % HOLD == 0) != (split == "dev"): continue
                a, b = int(offs[j]), int(offs[j + 1]); pos = a; first = True
                while b - pos >= min_len - 1:
                    n = min(T - (1 if first else 0), b - pos)
                    n = (n + (1 if first else 0)) // 256 * 256 - (1 if first else 0)      # row length (with the EOT of a first piece) is a multiple of 256
                    if n + (1 if first else 0) < min_len: break
                    rows.append((mi, pos, n, first)); pos += n; first = False
        random.Random(seed).shuffle(rows)
        s.rows = rows[:limit] if limit else rows; s.i = 0
        s.tokens = sum(r[2] for r in s.rows)

    def row(s, k):
        mi, pos, n, first = s.rows[k % len(s.rows)]
        ids = np.asarray(s.maps[mi][pos:pos + n], dtype=np.int64)
        return np.concatenate([[0], ids]) if first else ids

    def next(s, dev):
        x = torch.from_numpy(s.row(s.i)).to(dev)[None]; s.i += 1
        return x, None, x.numel() - 1

    def state(s): return s.i

    def restore(s, pos): s.i = int(pos or 0)


class ChatRows:
    def __init__(s, path, max_len, micro_tokens, seed):
        s.rows = pt_sft.load_rows(path, max_len); s.micro, s.seed, s.ep, s.q, s.used = micro_tokens, seed, 0, [], 0

    def next(s, dev):
        if not s.q:
            s.q = pt_sft.make_batches(s.rows, s.micro, s.seed, s.ep); s.ep += 1; s.used = 0
        b = s.q.pop(); s.used += 1; x, w = pt_sft.to_tensors(s.rows, b, dev)
        return x, w, int(w.sum())

    def state(s): return [s.ep, s.used]

    def restore(s, pos):
        if not pos or not pos[0]: return
        s.ep, s.used = int(pos[0]), int(pos[1]); s.q = pt_sft.make_batches(s.rows, s.micro, s.seed, s.ep - 1)
        if s.used: del s.q[len(s.q) - s.used:]                          # the batches already consumed in this epoch (taken from the end)


def pos_loss(eng, rows, dev):
    """Mean next-token loss per position range over rows (list of 1-D id arrays)."""
    tot = np.zeros(len(EDGES) - 1); cnt = np.zeros(len(EDGES) - 1); loss = n = 0.0
    for ids in rows:
        x = torch.from_numpy(ids).to(dev)[None]; eng.keep_nll = []
        eng.step(x, None, denom=1.0, backward=False)
        nll = torch.cat(eng.keep_nll).float().cpu().numpy(); eng.keep_nll = None          # target t+1 from position t
        loss += nll.sum(); n += len(nll)
        for k in range(len(EDGES) - 1):
            seg = nll[EDGES[k]:EDGES[k + 1]]; tot[k] += seg.sum(); cnt[k] += len(seg)
    out = {f"{EDGES[k] // 1024}-{EDGES[k + 1] // 1024}K": round(float(tot[k] / cnt[k]), 4) for k in range(len(EDGES) - 1) if cnt[k]}
    out["all"] = round(float(loss / max(1, n)), 4)
    return out


def pos_loss_short(eng, rows, dev, piece=8192, stride=4096):
    """Control for pos_loss: the same targets scored with only stride..piece tokens of context (the row is cut into overlapping pieces of
    `piece` tokens every `stride`; the second half of every piece is scored). pos_loss minus this = what the model gains from the context
    beyond 8K; positions below `piece` are not reported."""
    tot = np.zeros(len(EDGES) - 1); cnt = np.zeros(len(EDGES) - 1)
    for ids in rows:
        for a in range(stride, len(ids) - piece + 1, stride):
            x = torch.from_numpy(ids[a:a + piece]).to(dev)[None]; eng.keep_nll = []
            eng.step(x, None, denom=1.0, backward=False)
            nll = torch.cat(eng.keep_nll).float().cpu().numpy()[stride - 1:]; eng.keep_nll = None      # targets at row positions a + stride .. a + piece - 1
            p0 = a + stride - 1
            for k in range(len(EDGES) - 1):
                lo, hi = max(EDGES[k], p0), min(EDGES[k + 1], p0 + len(nll))
                if hi > lo: tot[k] += nll[lo - p0:hi - p0].sum(); cnt[k] += hi - lo
    return {f"{EDGES[k] // 1024}-{EDGES[k + 1] // 1024}K": round(float(tot[k] / cnt[k]), 4) for k in range(len(EDGES) - 1) if cnt[k]}


def probe(cfg, model, eng_all, say):
    """Time, peak memory and loss by row length for the settings of cfg (no weight changes). One step per length."""
    p = cfg["probe"]; dev = next(model.parameters()).device; res = {}
    groups = tuple(cfg["groups"].split(","))
    def make(logn, recompute=cfg["recompute"]):
        e = LCEngine(model, groups, loss_chunk=cfg["loss_chunk"], logn_base=logn, recompute=recompute, ckpt=cfg["ckpt"]); e.perm = eng_all.perm; return e
    eng = make(cfg["logn"]); opt = CompactAdamW(model, lr=1e-6, betas=(cfg["beta1"], cfg["beta2"]), named=eng.named) if p.get("with_optimizer", True) else None
    store = DocStore(p["store"], max(p["lengths"]), min_len=min(p["lengths"]), split=p.get("split", "all")) if p.get("store") else None
    say(f"probe: {eng.n_train / 1e9:.2f}B trained parameters, lowest trained layer {eng.low}, dev rows {len(store.rows) if store else 0}")
    for T in p["lengths"]:
        r = res[str(T)] = {}
        try:
            if store:
                cand = [k for k, rr in enumerate(store.rows) if rr[2] + (1 if rr[3] else 0) >= T]
                if not cand: r["skipped"] = "no dev row this long"; continue
                ids = store.row(cand[0])[:T]
            else:
                ids = np.random.default_rng(T).integers(32, 65536, T)
            x = torch.from_numpy(np.asarray(ids, dtype=np.int64)).to(dev)[None]
            for name, e in (("loss", make(0)), ("loss_logn", eng)):                        # forward only, without and with the query factor
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                r[name] = round(e.step(x, None, backward=False)[0], 4); torch.cuda.synchronize()
                r[name + "_s"] = round(time.time() - t0, 2)
            r["fwd_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            r["pos_loss"] = pos_loss(make(0), [np.asarray(ids, dtype=np.int64)], dev); r["pos_loss_logn"] = pos_loss(eng, [np.asarray(ids, dtype=np.int64)], dev)
            for rep in range(2):                                                           # second run: compiled kernels are warm
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                eng.step(x, None); torch.cuda.synchronize(); r["step_s"] = round(time.time() - t0, 2)
            r.update(step_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1), tok_s=round(T / r["step_s"]), **eng.last)
            if T == p["lengths"][0] and p.get("grad_check", True):                         # same gradient with and without recomputation
                ga = [q.grad.float().clone() for _, q in eng.named[:40]]; eng.zero_grads()
                e2 = make(cfg["logn"], recompute=not eng.last["recompute"]); e2.step(x, None)
                num = sum(float((a * q.grad.float()).sum()) for a, (_, q) in zip(ga, e2.named[:40]))
                den = math.sqrt(sum(float((a * a).sum()) for a in ga) * sum(float((q.grad.float() ** 2).sum()) for _, q in e2.named[:40]))
                r["grad_cos_tape_vs_recompute"] = round(num / max(den, 1e-30), 6); del ga, e2
            eng.zero_grads(); say(f"probe T={T}: {json.dumps(r)}")
        except torch.OutOfMemoryError:
            r["oom"] = True; eng.zero_grads(); torch.cuda.empty_cache(); say(f"probe T={T}: out of memory"); break
        finally:
            x = None; torch.cuda.empty_cache()
    eng.zero_grads(); del opt
    return None, dict(event="probe", lengths=res)


def train(cfg, model, eng_all, say=print):
    cfg = {**DEFAULTS, **cfg}; out = cfg["out"]; os.makedirs(out, exist_ok=True); dev = next(model.parameters()).device
    json.dump(cfg, open(os.path.join(out, "run_config.json"), "w"), indent=1)
    if cfg.get("probe"):
        eng, res = probe(cfg, model, eng_all, say); json.dump(res, open(os.path.join(out, "probe.json"), "w"), indent=1); return eng, res
    eng = LCEngine(model, tuple(cfg["groups"].split(",")), loss_chunk=cfg["loss_chunk"], logn_base=cfg["logn"], recompute=cfg["recompute"], ckpt=cfg["ckpt"])
    eng.perm = eng_all.perm
    srcs = []
    for k, sc in enumerate(cfg["sources"]):
        if sc["kind"] == "doc": o = DocStore(sc["store"], sc["T"], sc.get("min_len", 4096), "train", cfg["seed"] + k, sc.get("limit", 0))
        else: o = ChatRows(sc["path"], sc.get("max_len", 2048), sc.get("micro_tokens", 11000), cfg["seed"] + k)
        srcs.append(dict(name=sc["name"], share=float(sc["share"]), src=o, served=0))
    tot_share = sum(x["share"] for x in srcs)
    devs = [(dc["name"], [DocStore(dc["store"], dc["T"], dc.get("min_len", dc["T"] // 2), dc.get("split", "dev"), 7).row(i) for i in range(dc.get("rows", 4))]) for dc in cfg["dev"]]
    from pt_engine import lr_mult_exact
    opt = CompactAdamW(model, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), weight_decay=cfg["weight_decay"], lr_mult=cfg["lr_mult"], named=eng.named,
                       lr_exact=lr_mult_exact(eng.named, cfg.get("lr_mult_group")))
    total, warm = cfg["steps"], max(1, cfg["warmup_steps"])
    def lr_at(s):
        if s < warm: return cfg["lr"] * (s + 1) / warm
        p = (s - warm) / max(1, total - warm); lo = cfg["min_lr_ratio"]; return cfg["lr"] * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))
    lf = open(os.path.join(out, "log.jsonl"), "a")
    def rec(**k):
        lf.write(json.dumps(k) + "\n"); lf.flush()
    rec(event="start", steps=total, trained_params=eng.n_train, groups=cfg["groups"], logn=cfg["logn"], low=eng.low,
        sources={x["name"]: dict(share=x["share"], rows=len(x["src"].rows), tokens=int(getattr(x["src"], "tokens", 0))) for x in srcs})
    def run_dev(step):
        for name, rows in devs:
            rec(event="dev", step=step, name=name, **pos_loss(eng, rows, dev))
            if step in (0, total): rec(event="dev_short_context", step=step, name=name, **pos_loss_short(eng, rows, dev))
    # ---- resume: a checkpoint of this run (written every save_every steps) is picked up when the request is run again after a crash or a stop
    ckd, ckj = os.path.join(out, "ckpt_delta.pt"), os.path.join(out, "ckpt.json"); start = 0; seen = 0
    if cfg.get("resume", True) and os.path.exists(ckj) and os.path.exists(ckd):
        ck = json.load(open(ckj)); eng.load_delta(torch.load(ckd, map_location="cpu")); start = int(ck["step"]); seen = int(ck.get("seen", 0))
        for x in srcs:
            st = ck["sources"].get(x["name"], {}); x["served"] = st.get("served", 0); x["src"].restore(st.get("pos"))
        rec(event="resume", step=start, note="optimizer moments start from zero: the learning rate ramps up again over 10 steps")
        say(f"lcpt {cfg['name']}: resumed from step {start}")
    else: run_dev(0)
    t_start = time.time(); seen0 = seen; ema = None; res_dev = {}
    for step in range(start + 1, total + 1):
        t0 = time.time(); micro = []; ntok = 0; t_data = 0.0
        while ntok < cfg["step_tokens"]:                                # the source that is furthest behind its share (in processed tokens) goes next
            all_served = sum(x["served"] for x in srcs) + 1
            x = max(srcs, key=lambda q: q["share"] / tot_share - q["served"] / all_served)
            xb, wb, n = x["src"].next(dev); micro.append((xb, wb, x, n)); ntok += xb.numel(); x["served"] += xb.numel()
        t_data = time.time() - t0
        present = {id(x): x for _, _, x, _ in micro}; wsum = sum(x["share"] for x in present.values())
        supk = {k: sum(n for _, _, x, n in micro if id(x) == k) for k in present}          # supervised tokens per source in this step
        loss = 0.0; by = {}; sup = sum(supk.values())
        for attempt in range(3):                                        # loss of the step = sum over sources of share x mean loss of that source
            loss = 0.0; by = {}; tm = {}
            try:
                for xb, wb, x, n in micro:
                    t1 = time.time(); l = eng.step(xb, wb, denom=supk[id(x)] * wsum / x["share"])[0]; loss += l; by[x["name"]] = by.get(x["name"], 0.0) + l * wsum / x["share"]
                    k = f'{x["name"]}:{"re" if eng.last.get("recompute") else "tape"}'; a = tm.setdefault(k, [0.0, 0]); a[0] += time.time() - t1; a[1] += xb.numel()
                break
            except torch.OutOfMemoryError:                              # a half-finished micro-batch has left partial gradients: redo the whole step, saving more memory
                eng.zero_grads(); torch.cuda.empty_cache()
                if eng.recompute is not True: eng.recompute = True
                elif eng.ckpt != "cpu": eng.ckpt = "cpu"
                else: raise
                rec(event="oom_retry", step=step, recompute=eng.recompute, ckpt=eng.ckpt)
        else: raise RuntimeError("out of memory three times in one step")
        seen += ntok; del micro; t_opt = time.time()
        if not math.isfinite(loss): rec(event="nan", step=step); raise RuntimeError("loss is not finite; no update was made")
        gn = opt.step(lr=lr_at(step - 1) * (min(1.0, (step - start) / 10) if start else 1.0), clip=cfg["clip"])   # raises before any change on a NaN gradient
        ema = loss if ema is None else 0.9 * ema + 0.1 * loss
        if step % cfg["log_every"] == 0 or step == total:
            rec(event="step", step=step, loss=round(loss, 5), ema=round(ema, 5), lr=lr_at(step - 1), gnorm=round(gn, 4), sup=sup, s=round(time.time() - t0, 2),
                tok_s=round((seen - seen0) / (time.time() - t_start)), mean_loss={k: round(v, 4) for k, v in by.items()}, opt_s=round(time.time() - t_opt, 2),
                tok_s_by={k: round(v[1] / max(v[0], 1e-6)) for k, v in tm.items()}, data_s=round(t_data, 2))
        if cfg["dev_every"] and step % cfg["dev_every"] == 0 and step < total: run_dev(step)
        if cfg["save_every"] and step % cfg["save_every"] == 0 and step < total:      # checkpoint: the trained tensors + where every data source stands
            t1 = time.time(); torch.save(eng.delta_state(), ckd + ".tmp"); os.replace(ckd + ".tmp", ckd)
            json.dump(dict(step=step, seen=seen, sources={x["name"]: dict(served=x["served"], pos=x["src"].state()) for x in srcs}), open(ckj + ".tmp", "w")); os.replace(ckj + ".tmp", ckj)
            rec(event="ckpt", step=step, s=round(time.time() - t1, 1))
    run_dev(total)
    res = dict(event="done", steps=total, seconds=round(time.time() - t_start, 1), tokens=seen, tok_s=round((seen - seen0) / max(1e-9, time.time() - t_start)), final_ema=ema, resumed_from=start,
               logn=cfg["logn"], served={x["name"]: x["served"] for x in srcs})
    rec(**res); eng.zero_grads(); del opt; torch.cuda.empty_cache()
    json.dump(dict(global_logn_base=cfg["logn"], note="use this value as config.global_logn_base when the delta is applied"), open(os.path.join(out, "lc_config.json"), "w"))
    return eng, res
