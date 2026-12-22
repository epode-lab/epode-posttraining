#!/usr/bin/env python3
"""OpenAI MRCR (openai/mrcr, MIT): multi-round co-reference over long multi-turn chats, 2 / 4 / 8 needles.

The prompt is the dataset's message list (rendered as a Saga multi-turn chat in chat mode, a plain transcript in base
mode); the model must reproduce the i-th of several near-identical requested pieces with a random prefix prepended.
Official metric (README grade()): 0 unless the response starts with the random prefix, else difflib SequenceMatcher
ratio between response and answer with the prefix removed.
Binning by tok17 length (OpenAI bins by o200k tokens): a row goes to bin L if L/2 < prompt tokens + max_new <= L
(everything <= 4096 goes to the 4K bin). max_new = clamp(1.3 x answer tokens + 64, 256, 2048) (only a generation
budget; the official runs used large limits). The tok17 length index of all rows <= 800K chars is cached in
<evaldata>/prep/mrcr_tok17_index.json.
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longx_common import RAW, EVALDATA, Prompter, seeded, mean
from longx_metrics import mrcr_grade

MRCR = RAW / "openai__mrcr"
INDEX = EVALDATA / "prep" / "mrcr_tok17_index.json"
MAX_CHARS = 800_000        # > 128K tok17 tokens for any MRCR row (about 4.3 chars / token)


def _files():
    return sorted(MRCR.glob("*needle/*.parquet"))


def index(tok, log=print):
    """[{file, row, n_needles, n_prompt (chat layout), n_answer, n_chars}] for rows <= MAX_CHARS (cached)."""
    if INDEX.exists():
        return json.loads(INDEX.read_text())
    import pyarrow.parquet as pq
    nl = len(tok.nl)
    out = []
    for f in _files():
        t = pq.read_table(f).to_pylist()
        for i, r in enumerate(t):
            if int(r["n_chars"]) > MAX_CHARS:
                continue
            msgs = json.loads(r["prompt"])
            # chat layout length without building the ids: [EOT] + per message (role, nl, content, END, nl) + (ASSIST, nl)
            lens = tok.counts([m["content"] for m in msgs])      # batch encode: parallel over messages
            n_prompt = 1 + sum(1 + nl + c + 1 + nl for c in lens) + 1 + nl
            out.append({"file": f.relative_to(MRCR).as_posix(), "row": i, "n_needles": int(r["n_needles"]),
                        "n_prompt": n_prompt, "n_answer": len(tok.enc(r["answer"])), "n_chars": int(r["n_chars"])})
        log(f"[mrcr] indexed {f.name}: {len(out)} rows so far")
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    tmp = INDEX.with_suffix(".partial")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, INDEX)
    return out


def max_new_for(n_answer):
    return int(min(2048, max(256, 1.3 * n_answer + 64)))


def bin_of(total, lengths):
    for L in sorted(lengths):
        if total <= L and (total > L // 2 or L == min(lengths)):
            return L
    return None


def build(tok, L, n=None, seed=0, needles=(2, 4, 8), all_lengths=(4096, 8192, 16384, 32768, 65536, 131072), log=print):
    """n rows per needle count whose (prompt + max_new) falls in bin L (seeded subsample)."""
    import pyarrow.parquet as pq
    idx = index(tok, log)
    out, tables = [], {}
    base_overhead = 16                      # base-mode transcript ("User: " / "Assistant: " labels) is a bit longer
    for k in needles:
        rows = [x for x in idx if x["n_needles"] == k and
                bin_of(x["n_prompt"] + base_overhead + max_new_for(x["n_answer"]) + 2, all_lengths) == L]
        if n is not None and n < len(rows):
            rng = seeded("mrcr", k, L, seed)
            rows = [rows[i] for i in sorted(rng.sample(range(len(rows)), n))]
        for x in rows:
            if x["file"] not in tables:
                tables[x["file"]] = pq.read_table(MRCR / x["file"]).to_pylist()
            r = tables[x["file"]][x["row"]]
            out.append({"id": f"mrcr/{k}needle/{L}/{x['file'].split('/')[-1]}#{x['row']}", "bench": "mrcr",
                        "task": f"{k}needle", "length": L, "messages": json.loads(r["prompt"]),
                        "max_new": max_new_for(x["n_answer"]), "gold": r["answer"],
                        "prefix": r["random_string_to_prepend"], "n_tok": x["n_prompt"] + max_new_for(x["n_answer"]),
                        "desired_msg_index": r["desired_msg_index"], "total_messages": r["total_messages"]})
        log(f"[mrcr] {k}needle L={L} n={len(rows)}")
    return out


def score_one(r, pred):
    return mrcr_grade(pred, r["gold"], r["prefix"])


def aggregate(reqs, scores):
    by = {}
    for r, s in zip(reqs, scores):
        by.setdefault(r["task"], []).append(s)
    per = {t: round(100 * mean(v), 2) for t, v in sorted(by.items())}
    return {"score": round(mean(per.values()), 2) if per else None, "per_task": per,
            "n_per_task": {t: len(v) for t, v in by.items()}}
