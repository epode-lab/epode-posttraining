#!/usr/bin/env python3
"""pt_rl.py: on-policy reinforcement learning with verifiable rewards for Odyssey 15B (runner kind "rl"), all in one process.

Config (json in /data/pt/queue):
  {"name": "...", "kind": "rl", "init_from": ".../delta.pt", "algo": "grpo" | "rft", "pool": "/data/pt/pools/math.jsonl", "rounds": 20,
   "prompts": 192, "k": 8, "temp": 1.0, "max_new": 512, "lr": 2e-6, "groups": "attn,norm,shared,dense,emb", "anchor": {"path": ".../train.jsonl", "tokens": 16000},
   "eval_every": 5, "eval_tasks": ["gsm8k", "math500"]}
Pool rows (sampler/build_pools.py): {"id", "kind": "math" | "code" | "if", "prompt", math: "gold"; code: "tests"; if: "instruction_id_list", "kwargs"}.

One round
  1. `prompts` problems are drawn from the pool (no problem twice before the pool is used up).
  2. Each gets `k` answers sampled from the CURRENT weights at temperature `temp` (fast generation path with Gumbel-max sampling,
     longctx/patch_sample.py: generate(..., sample_temperature=T); the prompt is repeated k times in the batch).
  3. Reward 1 if the answer is verified (final answer equal to the gold answer / the tests pass / every constraint holds), ended by itself
     and does not loop; else 0.
  4. grpo: advantage = (reward - mean of the prompt's k rewards) / (their standard deviation), clipped to +-adv_clip; prompts whose k answers
     all got the same reward give no signal and are skipped. Loss = - sum over answers of advantage x mean log-probability of the answer's
     tokens, divided by the number of prompts used: answers better than their siblings become more likely, worse ones less likely
     (negative advantages are multiplied by neg_scale). One optimizer step per round, so the samples are exactly on-policy (no ratio needed).
     rft: reward-filtered training: only verified answers, weight 1, the shortest `keep` distinct ones per prompt (plain supervised step).
  5. Optional anchor: `anchor.tokens` supervised tokens of ordinary SFT rows are added to the same step (keeps the chat behaviour in place).
Sampler: by default the in-process generator; with "sampler": {"kind": "vllm", "model_dir": ..., "gpu_mem": 0.3} a vLLM server on the same GPU
(pt_vllm.py) samples instead, and the trained parameters are pushed into it after every optimizer step (still exactly on-policy up to
bf16 numerics). A greedy comparison against the in-process generator on 8 prompts is logged at the start ("sampler_check").
Logged per round: share of verified answers, share of prompts with at least one, share of prompts that gave signal, answer length, loss,
gradient norm, sampling and training seconds. Every `eval_every` rounds the fast evaluation runs on `eval_tasks`."""
import json, math, os, random, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
import pt_sft
from pt_lc_engine import LCEngine
from pt_opt import CompactAdamW
from pt_engine import lr_mult_exact
from pt_eval import generate

DEFAULTS = dict(groups="attn,norm,shared,dense,emb", algo="grpo", rounds=10, prompts=192, k=8, temp=1.0, max_new=512, lr=2e-6, lr_mult={}, clip=1.0, beta1=0.9, beta2=0.95,
                adv_clip=3.0, neg_scale=1.0, keep=2, sampler=None, top_p=1.0, seed=1222, micro_tokens=11000, gen_bs=128, gen_budget=72000, eval_every=0, eval_tasks=None, anchor=None, expert_k=0, warmup_rounds=2)
END = 9


def _run_code(prog, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=os.environ.get("TMPDIR", "/tmp")) as f: f.write(prog + "\n\nprint('__PT_PASS__')\n"); p = f.name   # passes only if the tests run to the end (sys.exit(0) in a reply is a fail)
    try:
        r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout, cwd=os.path.dirname(p)); r = (r.returncode == 0 and "__PT_PASS__" in r.stdout); return r
    except Exception: return False
    finally:
        try: os.unlink(p)
        except OSError: pass


def _code_of(reply):
    b = re.findall(r"```(?:python|py)?\n(.*?)```", reply, re.S)
    return max(b, key=len) if b else reply


def rewards(rows, texts, stopped, k):
    """rows: problems; texts, stopped: k answers per problem, flat. -> list of 0/1."""
    import chat_eval
    ok = [False] * len(texts); code = []
    for i, r in enumerate(rows):
        for j in range(k):
            n = i * k + j; t = texts[n]
            if not stopped[n] or not t.strip() or chat_eval.loops(t): continue
            if r["kind"] == "math": ok[n] = bool(chat_eval.correct(t, r["gold"]))            # main thread: math_verify uses signals
            elif r["kind"] == "code": code.append((n, _code_of(t) + "\n\n" + r["tests"] + "\n"))
            else:
                import if_round
                ok[n] = bool(if_round.follows(r, t))
    if code:
        with ThreadPoolExecutor(32) as ex:
            for (n, _), good in zip(code, ex.map(_run_code, [c for _, c in code])): ok[n] = bool(good)
    return [1.0 if x else 0.0 for x in ok]


def advantages(rw, k, algo, adv_clip, neg_scale, keep, texts):
    """-> per-answer weight (0 = not used) and the number of prompts that contribute."""
    adv = [0.0] * len(rw); used = 0
    for g in range(0, len(rw), k):
        r = rw[g:g + k]
        if algo == "rft":
            seen = set(); order = sorted((j for j in range(k) if r[j] > 0), key=lambda j: len(texts[g + j])); n = 0
            for j in order:
                if texts[g + j] in seen or n >= keep: continue
                seen.add(texts[g + j]); adv[g + j] = 1.0; n += 1
            used += n > 0
        else:
            m = sum(r) / k; sd = (sum((x - m) ** 2 for x in r) / k) ** 0.5
            if sd < 1e-6: continue
            used += 1
            for j in range(k):
                a = max(-adv_clip, min(adv_clip, (r[j] - m) / sd)); adv[g + j] = a if a > 0 else a * neg_scale
    return adv, used


def batches(seqs, micro_tokens):
    """seqs: list of (ids, n_prompt, weight per reply token). Micro-batches of similar length, right-padded."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0])); out, cur, tmax = [], [], 0
    for i in order:
        t = pt_sft.pad_len(max(tmax, len(seqs[i][0])))
        if cur and t * (len(cur) + 1) > micro_tokens: out.append(cur); cur, t = [], pt_sft.pad_len(len(seqs[i][0]))
        cur.append(i); tmax = t
    if cur: out.append(cur)
    return out


def tensors(seqs, idx, dev):
    T = pt_sft.pad_len(max(len(seqs[i][0]) for i in idx)); x = np.zeros((len(idx), T), dtype=np.int64); w = np.zeros((len(idx), T - 1), dtype=np.float32)
    for b, i in enumerate(idx):
        ids, n_p, wt = seqs[i]; x[b, :len(ids)] = ids; w[b, n_p - 1:len(ids) - 1] = wt          # target at position p has its weight at index p - 1
    return torch.from_numpy(x).to(dev), torch.from_numpy(w).to(dev)


def train(cfg, model, eng_all, R, ev=None, say=print):
    cfg = {**DEFAULTS, **cfg}; out = cfg["out"]; os.makedirs(out, exist_ok=True); dev = next(model.parameters()).device
    json.dump(cfg, open(os.path.join(out, "run_config.json"), "w"), indent=1)
    eng = LCEngine(model, tuple(cfg["groups"].split(",")), loss_chunk=4096, recompute="auto", expert_k=cfg["expert_k"]); eng.perm = eng_all.perm
    opt = CompactAdamW(model, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), lr_mult=cfg["lr_mult"], named=eng.named, lr_exact=lr_mult_exact(eng.named, cfg.get("lr_mult_group")))
    pool = [json.loads(l) for l in open(cfg["pool"])]; rng = random.Random(cfg["seed"]); rng.shuffle(pool); cursor = 0; k = cfg["k"]
    if cfg["anchor"]:
        arows = pt_sft.load_rows(cfg["anchor"]["path"], cfg["anchor"].get("max_len", 2048)); aq = []
    lf = open(os.path.join(out, "log.jsonl"), "a"); sf = open(os.path.join(out, "samples.jsonl"), "a")
    def rec(**kw):
        lf.write(json.dumps(kw) + "\n"); lf.flush()
    rec(event="start", algo=cfg["algo"], pool=len(pool), rounds=cfg["rounds"], prompts=cfg["prompts"], k=k, temp=cfg["temp"], trained_params=eng.n_train, groups=cfg["groups"])
    check_sampling(cfg)
    t_all = time.time(); hist = []; smp = None
    if cfg["sampler"]:
        from pt_vllm import VllmSampler
        smp = VllmSampler(cfg["sampler"], out); rec(event="sampler_up", seconds=smp.start())
        sync_names = sorted({n.split("::")[0] for n, _ in eng.named})
        rec(event="sampler_sync", **smp.sync(model, sync_names))
        R0 = [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in pool[-8:]]; rec(event="sampler_check", **smp.check(model, R0))
        if cfg.get("sampler_compare"):                                  # same prompts, both samplers, temperature sampling: stop / length / reward
            rows_c = pool[-8 - cfg["sampler_compare"]:-8]; Pc = [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in rows_c]
            for nm, oc in (("vllm", smp.sample(Pc, k, cfg["temp"], cfg["max_new"], cfg["top_p"])),
                           ("in_process", generate(model, [p for p in Pc for _ in range(k)], cfg["max_new"], bs=cfg["gen_bs"], budget=cfg["gen_budget"], temp=cfg["temp"]))):
                rw_c = rewards(rows_c, [R.reply_text(ids) for ids, _ in oc], [st for _, st in oc], k)
                rec(event="sampler_compare", sampler=nm, answers=len(oc), ok_rate=round(sum(rw_c) / len(rw_c), 4), stop=round(sum(st for _, st in oc) / len(oc), 4),
                    mean_len=round(sum(len(ids) for ids, _ in oc) / len(oc), 1))
    try:
        return _rounds(cfg, model, eng, opt, R, ev, say, pool, rng, k, out, lf, sf, rec, t_all, hist, smp, sync_names if smp else None, arows if cfg["anchor"] else None)
    finally:
        if smp is not None: smp.stop()


def check_sampling(cfg):
    """The in-process sampler (pt_eval.generate) applies the temperature but not top_p; the vLLM sampler applies both. With top_p < 1
    the two would draw from different distributions, so top_p < 1 needs the vLLM sampler, and a comparison of the two needs top_p 1."""
    top_p = float(cfg.get("top_p", 1.0))
    if top_p < 1.0 and not cfg.get("sampler"):
        raise ValueError(f"top_p={top_p} needs the vLLM sampler: the in-process sampler does not apply top_p")
    if top_p < 1.0 and cfg.get("sampler_compare"):
        raise ValueError(f"sampler_compare with top_p={top_p} would compare different distributions (the in-process sampler has no top_p)")


def policy_update(cfg, eng, opt, seqs, used, lr, rd, rec, dev, arows=None, aq=None, attempts=3):
    """One policy update of a round: the backward pass over the advantage-weighted rows (and the anchor rows, if any), then the
    optimizer step. Returns (loss, gradient norm, anchor queue).

    Out of memory: the partial gradients are dropped and the round is done again with layer recomputation; the anchor queue is restored,
    so a retry consumes the same rows. After `attempts` failures it raises, and the optimizer never steps on an unfinished backward
    pass. A non-finite loss raises before the step; a non-finite gradient norm raises inside the step before anything changes."""
    aq = [] if aq is None else aq
    for attempt in range(attempts):
        loss, queue0 = 0.0, list(aq)
        try:
            for b in batches(seqs, cfg["micro_tokens"]):
                x, w = tensors(seqs, b, dev)
                loss += eng.step(x, w, denom=float(used))[0]
            anchor_loss = 0.0
            if cfg.get("anchor"):                                       # ordinary supervised rows in the same step
                if not arows:
                    raise ValueError("the anchor set has no rows")
                sup, micro, passes = 0, [], 0
                while sup < cfg["anchor"]["tokens"]:
                    if not aq:
                        if passes and sup == 0:                         # a whole pass added nothing: the rows supervise no token
                            raise ValueError("the anchor rows have no supervised tokens")
                        aq = pt_sft.make_batches(arows, cfg["micro_tokens"], cfg["seed"], rd)
                        passes += 1
                    b = aq.pop()
                    micro.append(b)
                    sup += int(sum(arows[i][1][1:].sum() for i in b))
                for b in micro:
                    x, w = pt_sft.to_tensors(arows, b, dev)
                    anchor_loss += eng.step(x, w, denom=float(sup) / cfg["anchor"].get("alpha", 1.0))[0]
            break
        except torch.OutOfMemoryError:
            eng.zero_grads()
            torch.cuda.empty_cache()
            eng.recompute = True
            aq = queue0
            rec(event="oom_retry", round=rd, attempt=attempt + 1)
    else:
        rec(event="oom", round=rd)
        raise RuntimeError(f"out of memory {attempts} times in one round; no update was made")
    if not (math.isfinite(loss) and math.isfinite(anchor_loss)):        # the policy loss and the anchor loss, each checked
        rec(event="nan", round=rd, loss=loss, anchor_loss=anchor_loss)
        raise RuntimeError("loss is not finite; no update was made")
    if cfg.get("anchor"):
        rec(event="anchor", round=rd, loss=round(anchor_loss, 5))
    gn = opt.step(lr=lr, clip=cfg["clip"])                              # raises before any change on a non-finite gradient
    return loss, gn, aq


def _rounds(cfg, model, eng, opt, R, ev, say, pool, rng, k, out, lf, sf, rec, t_all, hist, smp, sync_names, arows):
    cursor = 0; aq = []; dev = next(model.parameters()).device
    for rd in range(1, cfg["rounds"] + 1):
        if cursor + cfg["prompts"] > len(pool): rng.shuffle(pool); cursor = 0
        rows = pool[cursor:cursor + cfg["prompts"]]; cursor += cfg["prompts"]
        P = [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in rows]
        t0 = time.time()
        if smp is not None: o = smp.sample(P, k, cfg["temp"], cfg["max_new"], cfg["top_p"])
        else: o = generate(model, [p for p in P for _ in range(k)], cfg["max_new"], bs=cfg["gen_bs"], budget=cfg["gen_budget"], temp=cfg["temp"])
        t_gen = time.time() - t0; texts = [R.reply_text(ids) for ids, _ in o]; stopped = [s for _, s in o]
        rw = rewards(rows, texts, stopped, k); adv, used = advantages(rw, k, cfg["algo"], cfg["adv_clip"], cfg["neg_scale"], cfg["keep"], texts)
        seqs = []
        for n, a in enumerate(adv):
            if a == 0.0: continue
            p = P[n // k]; ids = list(o[n][0]) + ([END] if stopped[n] else [])
            if len(ids) < 2: continue
            seqs.append((np.asarray(p + ids, dtype=np.int64), len(p), a / len(ids)))
        solved = sum(any(rw[g:g + k]) for g in range(0, len(rw), k)); ntok = sum(len(ids) for ids, _ in o)
        stat = dict(event="round", round=rd, ok_rate=round(sum(rw) / len(rw), 4), solved=round(solved / len(rows), 4), signal=round(used / len(rows), 4), stop=round(sum(stopped) / len(stopped), 4),
                    mean_len=round(ntok / len(o), 1), gen_s=round(t_gen, 1), gen_tok_s=round(ntok / max(t_gen, 1e-6)), train_rows=len(seqs))
        for i in range(min(4, len(rows))):                              # a few groups per round for reading
            sf.write(json.dumps(dict(round=rd, id=rows[i].get("id"), rewards=rw[i * k:(i + 1) * k], texts=texts[i * k:i * k + 2]), ensure_ascii=False) + "\n")
        sf.flush()
        if seqs and used:
            t1 = time.time(); loss = 0.0
            lr = cfg["lr"] * min(1.0, rd / max(1, cfg["warmup_rounds"]))
            loss, gn, aq = policy_update(cfg, eng, opt, seqs, used, lr, rd, rec, dev, arows, aq)
            stat.update(loss=round(loss, 5), gnorm=round(gn, 4), lr=lr, train_s=round(time.time() - t1, 1))
            if smp is not None:
                sy = smp.sync(model, sync_names); stat.update(sync_s=round(sy["write_s"] + sy["load_s"], 1))
        rec(**stat); hist.append(stat["ok_rate"]); say(f"rl {cfg['name']} round {rd}: {json.dumps({k_: stat[k_] for k_ in ('ok_rate', 'solved', 'signal', 'stop', 'mean_len', 'gen_tok_s', 'train_rows') if k_ in stat})}")
        if ev is not None and cfg["eval_every"] and rd % cfg["eval_every"] == 0 and rd < cfg["rounds"]:
            e = ev.run(model, os.path.join(out, f"eval_r{rd}.json"), cfg["eval_tasks"]); rec(event="eval", round=rd, **{k_: v for k_, v in e.items() if not k_.endswith(("_s", "_len"))})
    res = dict(event="done", rounds=cfg["rounds"], seconds=round(time.time() - t_all, 1), ok_first=hist[0] if hist else None, ok_last3=round(sum(hist[-3:]) / max(1, len(hist[-3:])), 4) if hist else None)
    rec(**res); eng.zero_grads(); del opt; torch.cuda.empty_cache()
    return eng, res
