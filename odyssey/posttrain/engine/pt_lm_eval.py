#!/usr/bin/env python3
"""pt_lm_eval.py: language-modelling checks for post-trained weights, scored with the training engine's forward pass (no generation).

RealBench core set (pretrain_next/realbench_20261222; Pro /opt/realbench_v1/core_v1): minimal pairs from fresh real-world text, 21 domains,
three families: language (agreement, word order, entity, ...), code (identifier, mutation, ...), maths. An item = prefix + good / prefix + bad;
it is passed when the whole string with the good continuation is more likely. Tokenizer and start token exactly as in pair_score.py on Pro
([EOT] + encode(prefix + continuation)), so the numbers line up with the base-model table (Odyssey 37750 merge: 84.73 on medium + hard).
Reported: realbench (accuracy on the medium + hard tiers), realbench_all, realbench_lang / _code / _math (medium + hard), realbench_n.
Why it is in the post-training suite: chat fine-tuning must not damage grammar, code understanding or the raw language model.
limit = items per (domain, type), seeded; 0 = the whole core set (about 13M tokens with both strings)."""
import glob, json, os, random, time
import numpy as np, torch


class RealBench:
    def __init__(s, root="/data/pt/realbench/core_v1", limit=40, tok="/opt/fd1t/tok/bpe65536_r1.json"):
        from tokenizers import Tokenizer
        s.tok = Tokenizer.from_file(tok); s.items = []
        for f in sorted(glob.glob(os.path.join(root, "*.jsonl"))):
            by = {}
            for l in open(f):
                it = json.loads(l); by.setdefault(it["type"], []).append(it)
            for t, lst in sorted(by.items()):
                if limit: random.Random(f"{os.path.basename(f)}:{t}").shuffle(lst); lst = lst[:limit]
                s.items += lst
        assert s.items, f"no RealBench items in {root}"
        enc = lambda x: [0] + s.tok.encode(x, add_special_tokens=False).ids
        s.seqs = [np.asarray(enc(it["prefix"] + it[k]), dtype=np.int64) for it in s.items for k in ("good", "bad")]

    @torch.no_grad()
    def logprobs(s, eng, budget=60000):
        """Total log-probability of every sequence (targets 1..n-1), batched by length with right padding."""
        dev = next(eng.m.parameters()).device; order = sorted(range(len(s.seqs)), key=lambda i: -len(s.seqs[i])); out = np.zeros(len(s.seqs)); i = 0
        while i < len(order):
            L = len(s.seqs[order[i]]); T = L if L <= 1024 else (L + 255) // 256 * 256; b = max(1, budget // T); idx = order[i:i + b]; i += b
            x = np.zeros((len(idx), T), dtype=np.int64); w = np.zeros((len(idx), T - 1), dtype=np.float32)
            for r, j in enumerate(idx): q = s.seqs[j]; x[r, :len(q)] = q; w[r, :len(q) - 1] = 1.0
            eng.keep_nll = []; eng.step(torch.from_numpy(x).to(dev), torch.from_numpy(w).to(dev), denom=1.0, backward=False)
            nll = torch.cat(eng.keep_nll).double().cpu().numpy(); eng.keep_nll = None; k = 0          # kept targets come in row-major order
            for r, j in enumerate(idx): n = len(s.seqs[j]) - 1; out[j] = -nll[k:k + n].sum(); k += n
        return out

    def run(s, eng, budget=60000):
        t0 = time.time(); lp = s.logprobs(eng, budget); d = lp[0::2] - lp[1::2]
        fam = lambda t: t.split(".")[0]; hard = [it.get("tier") in ("medium", "hard") for it in s.items]
        def acc(sel): return round(100 * float(np.mean([d[i] > 0 for i in sel])), 2) if sel else None
        mh = [i for i, h in enumerate(hard) if h]
        res = dict(realbench=acc(mh), realbench_all=acc(list(range(len(d)))), realbench_n=len(mh), realbench_s=round(time.time() - t0, 1))
        for f, name in (("lang", "realbench_lang"), ("code", "realbench_code"), ("math", "realbench_math")): res[name] = acc([i for i in mh if fam(s.items[i]["type"]) == f])
        res["realbench_zh"] = acc([i for i in mh if s.items[i]["domain"].startswith("zh")])
        return res, [dict(id=it["id"], d=round(float(x), 4)) for it, x in zip(s.items, d)]
