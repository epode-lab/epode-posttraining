#!/usr/bin/env python3
"""pt_mine.py: on-policy mining inside the runner. The current model answers a pool of prompts greedily; every answer is checked and written
out with its flags, so that failures (loops, no natural stop, a broken constraint) can become the rejected side of preference pairs.
Pool rows: {"id", "prompt", optional "instruction_id_list" + "kwargs" (IFEval-registry constraints, checked with if_round.follows)}.
Output rows: {"id", "reply", "stop", "loop", "follows", "n_tok"}."""
import json, random, time


def mine(model, R, cfg, out):
    import chat_eval, if_round
    from pt_eval import generate
    rows = [json.loads(l) for l in open(cfg["pool"])]
    random.Random(cfg.get("seed", 1)).shuffle(rows); rows = rows[cfg.get("skip", 0):cfg.get("skip", 0) + cfg.get("n", 4000)]
    t0 = time.time(); o = generate(model, [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in rows], cfg.get("max_new", 768), cfg.get("bs", 128))
    st = dict(n=len(rows), stop=0, loop=0, follows=0, bad=0, tokens=0)
    with open(out, "w") as f:
        for r, (ids, stop) in zip(rows, o):
            t = R.reply_text(ids); lp = chat_eval.loops(t)
            ok = (bool(t.strip()) and bool(if_round.follows(r, t))) if r.get("instruction_id_list") else None
            st["stop"] += stop; st["loop"] += lp; st["follows"] += bool(ok); st["bad"] += (not stop) or lp or (ok is False); st["tokens"] += len(ids)
            f.write(json.dumps(dict(id=r["id"], reply=t, stop=stop, loop=lp, follows=ok, n_tok=len(ids)), ensure_ascii=False) + "\n")
    st["seconds"] = round(time.time() - t0, 1)
    return st
