#!/usr/bin/env python3
"""longx shared pieces for Odyssey 15B: paths, tokenizer, Odyssey prompt rendering (chat / base), middle truncation, an in-process engine
(the model already loaded by the post-training runner) and a fake engine for CPU tests.

Chat layout (the one the base saw in pretraining and that post-training uses, data/ody_chat.py):
    [EOT] ([SYSTEM] "\n" text)? [USER] "\n" text [ASSISTANT] "\n" reply [END] [USER] ... ; the prompt ends with [ASSISTANT] "\n" (+ answer prefix).
No end token after user or system text. Ids: system 6, user 4, assistant 5, END 9, EOT 0.
Base mode = plain completion: [EOT] + text (+ answer prefix), as RULER does for base models.
Lengths are counted in tokens of this tokenizer (65,536 BPE). The benchmark builders (longx_ruler, longx_niah, ...) are the ones written for
Saga 7B; only this module differs."""
import hashlib, json, os, random, re, sys, time
from pathlib import Path

ODY_TOK = "/opt/fd1t/tok/bpe65536_r1.json"
ROOT = Path(os.environ.get("LONGX_ROOT", "/data/pt/longctx"))
EVALDATA = Path(os.environ.get("LONGX_EVALDATA", str(ROOT / "evaldata")))
RAW = EVALDATA / "raw"
REQS = ROOT / "requests"
RESULTS = ROOT / "results"
SAGA_TOK = ODY_TOK

EOT, END, SYS_ID, USER_ID, ASSIST_ID = 0, 9, 6, 4, 5
ROLE_ID = {"system": SYS_ID, "user": USER_ID, "assistant": ASSIST_ID}
STOP_IDS = (END, EOT, USER_ID)
LENGTHS = {"2k": 2048, "4k": 4096, "8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536, "128k": 131072}


def parse_lengths(s):
    out = []
    for x in s.split(","):
        x = x.strip().lower()
        out.append((x, LENGTHS[x]) if x in LENGTHS else (x, int(x)))
    return out


def seeded(*parts):
    """Deterministic RNG from any parts (bench, length, index, seed)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


# ----------------------------------------------------------------------------- tokenizer
class Tok:
    """The 65,536 BPE tokenizer without added tokens (text never turns into control ids)."""

    def __init__(self, path=None):
        from tokenizers import Tokenizer
        payload = json.loads(Path(path or os.environ.get("LONGX_TOK", SAGA_TOK)).read_text())
        payload["added_tokens"] = []
        self.tok = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))
        self.nl = self.enc("\n")

    def enc(self, t):
        return self.tok.encode(t, add_special_tokens=False).ids if t else []

    def enc_batch(self, texts):
        return [e.ids for e in self.tok.encode_batch(list(texts), add_special_tokens=False)]

    def count(self, t):
        return len(self.enc(t))

    def counts(self, texts):
        return [len(x) for x in self.enc_batch(texts)]

    def dec_plain(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def decode(self, ids):
        """Ordinary ids (32..65535) decode as text; control ids become <|ctl_N|> (ev2 convention)."""
        out, body = [], []
        for i in ids:
            if 32 <= i < 65536:
                body.append(i)
            else:
                if body:
                    out.append(self.dec_plain(body)); body = []
                out.append("<|ctl_%d|>" % i)
        if body:
            out.append(self.dec_plain(body))
        return "".join(out)


# ----------------------------------------------------------------------------- prompt rendering
class Prompter:
    """Renders a request into token ids for --mode chat or --mode base.

    request fields: "user" (text), optional "system", optional "messages" (full multi-turn list, MRCR), optional
    "answer_prefix" (continued by the model, RULER style), optional "answer_prefix_base" (used instead of answer_prefix
    in base / raw rendering), optional "raw": true (LongBench few-shot / code tasks are fed without the chat template
    even to chat models, as LongBench's pred.py does)."""

    def __init__(self, tok, mode):
        assert mode in ("chat", "base")
        self.tok, self.mode = tok, mode

    def _chat(self, messages, prefix_ids):
        ids = [EOT]
        for m in messages:
            ids += [ROLE_ID[m["role"]]] + self.tok.nl + self.tok.enc(m["content"])
            if m["role"] == "assistant":
                ids += [END]
        return ids + [ASSIST_ID] + self.tok.nl + prefix_ids

    def _base_text(self, r):
        if r.get("messages"):     # multi-turn (MRCR) in base mode: plain transcript
            parts = [("User: " if m["role"] == "user" else "Assistant: " if m["role"] == "assistant" else "") + m["content"]
                     for m in r["messages"]]
            return "\n\n".join(parts) + "\n\nAssistant:"
        return ((r["system"] + "\n\n") if r.get("system") else "") + r["user"]

    def render(self, r):
        pre = r.get("answer_prefix") or ""
        if self.mode == "base" or r.get("raw"):
            pre = r.get("answer_prefix_base", pre) or ""
            return [EOT] + self.tok.enc(self._base_text(r) + pre)
        if r.get("messages"):
            msgs = r["messages"]
        else:
            msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + [{"role": "user", "content": r["user"]}]
        return self._chat(msgs, self.tok.enc(pre.lstrip()) if pre.strip() else [])

    def overhead(self, answer_prefix="", system=None):
        """Tokens the rendering adds around an empty user text (upper bound over both modes)."""
        a = len(self.__class__(self.tok, "chat").render({"user": "", "answer_prefix": answer_prefix, "system": system}))
        b = len(self.__class__(self.tok, "base").render({"user": "", "answer_prefix": answer_prefix, "system": system}))
        return max(a, b) + 2


def prompt_budget(tok, L, max_new, answer_prefix="", system=None, margin=8):
    """Max tokens of user text so that rendered prompt + max_new <= L in both modes."""
    p = Prompter(tok, "chat")
    return L - max_new - p.overhead(answer_prefix, system) - margin


# ----------------------------------------------------------------------------- truncation
def middle_truncate_ids(ids, max_tokens):
    if len(ids) <= max_tokens:
        return ids
    h = max_tokens // 2
    return ids[:h] + ids[len(ids) - (max_tokens - h):]


def middle_truncate_text(tok, text, max_tokens):
    """LongBench / InfiniteBench style middle truncation in tok17 tokens; returns (text, n_tokens_before, truncated).
    Very long texts are tokenized only at the head and tail (enough characters for max_tokens/2 each side)."""
    side = max(4096, max_tokens * 8)
    if len(text) <= 2 * side:
        ids = tok.enc(text)
        if len(ids) <= max_tokens:
            return text, len(ids), False
        t = middle_truncate_ids(ids, max_tokens)
        h = max_tokens // 2
        return tok.dec_plain(t[:h]) + tok.dec_plain(t[h:]), len(ids), True
    head, tail = tok.enc(text[:side]), tok.enc(text[-side:])
    h = max_tokens // 2
    if len(head) < h or len(tail) < max_tokens - h:      # pathological (very long tokens): tokenize everything
        ids = tok.enc(text)
        t = middle_truncate_ids(ids, max_tokens)
        return tok.dec_plain(t[:h]) + tok.dec_plain(t[h:]), len(ids), True
    est = int(len(text) / side * (len(head) + len(tail)) / 2)    # estimated total tokens (not exact)
    return tok.dec_plain(head[:h]) + tok.dec_plain(tail[len(tail) - (max_tokens - h):]), est, True


def fit_prompt(tok, prompter, r, L):
    """Run-time guard: rendered prompt + max_new must fit L. Middle-truncates the rendered ids by the few tokens a
    decode/re-encode round trip can add. Returns (ids, max_new, n_cut)."""
    ids = prompter.render(r)
    max_new = int(r["max_new"])
    room = L - max_new
    if len(ids) <= room:
        return ids, max_new, 0
    cut = len(ids) - room
    keep_tail = 64 + len(tok.enc(r.get("answer_prefix") or ""))   # never cut the question / assistant header
    if cut > len(ids) - keep_tail - 16:
        raise ValueError(f"request {r['id']} cannot fit {L}: {len(ids)} + {max_new}")
    mid = (len(ids) - keep_tail) // 2
    return ids[:mid - cut // 2] + ids[mid + (cut - cut // 2):], max_new, cut


# ----------------------------------------------------------------------------- engines
class InProcEngine:
    """Greedy generation with a model that is already loaded in this process (transformers-style generate with input_ids and
    attention_mask). Prompts are sorted by length and run in left-padded batches that hold at most `budget` tokens of
    (longest prompt + max_new) x rows, so a 128K prompt runs alone. A batch that runs out of memory is retried one row at a time;
    a single row that still does not fit is returned as finish "oom" with an empty answer."""

    def __init__(self, model, budget=72000, max_rows=64, log=print):
        import torch
        self.model, self.budget, self.max_rows, self.log, self.torch = model, budget, max_rows, log, torch
        self.dev = next(model.parameters()).device
        self.max_len, self.load_seconds, self.config_seen = 10**9, 0.0, {}
        c = getattr(model, "config", None)
        if c is not None:
            self.config_seen = {k: getattr(c, k, None) for k in ("seq", "rope_theta", "rope_theta_global", "window", "global_every", "global_logn_base")}

    def _batch(self, prompts, max_new, stop_ids):
        torch = self.torch
        L = max(len(p) for p in prompts)
        x = torch.zeros(len(prompts), L, dtype=torch.long, device=self.dev); am = torch.zeros_like(x)
        for k, p in enumerate(prompts):
            x[k, L - len(p):] = torch.as_tensor(p, device=self.dev); am[k, L - len(p):] = 1
        with torch.no_grad():
            o = self.model.generate(input_ids=x, attention_mask=am, max_new_tokens=int(max_new), do_sample=False,
                                    eos_token_id=list(stop_ids), pad_token_id=0)[:, L:].tolist()
        del x, am
        return o

    def generate(self, prompts, max_news, rids=None, stop_ids=STOP_IDS):
        torch = self.torch
        order = sorted(range(len(prompts)), key=lambda i: (-len(prompts[i]), -max_news[i]))
        res, b = [None] * len(prompts), 0
        while b < len(order):
            L, mn = len(prompts[order[b]]), max_news[order[b]]
            n = max(1, min(self.max_rows, self.budget // (L + mn)))
            idx = order[b:b + n]; b += n
            mn = max(max_news[i] for i in idx)
            groups = [idx]
            try:
                outs = {i: o for i, o in zip(idx, self._batch([prompts[i] for i in idx], mn, stop_ids))}
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); outs = {}
                for i in idx:
                    try:
                        outs[i] = self._batch([prompts[i]], max_news[i], stop_ids)[0]
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache(); outs[i] = None
                        self.log(f"[engine] out of memory on one row of {len(prompts[i])} tokens")
            for i in idx:
                g = outs[i]
                if g is None:
                    res[i] = ([], "oom"); continue
                g = g[:max_news[i]]
                stop = next((t for t, v in enumerate(g) if v in stop_ids), None)
                res[i] = (g[:stop] if stop is not None else g, "stop" if stop is not None else "length")
        return res


class FakeEngine:
    """CPU stand-in for tests. policy 'oracle' answers with each request's gold answer text (requests carry it in
    oracle[rid]), 'empty' answers nothing, 'echo' returns the last 40 prompt tokens."""

    def __init__(self, tok, policy="oracle"):
        self.tok, self.policy, self.max_len, self.load_seconds, self.config_seen = tok, policy, 10**9, 0.0, {}
        self.oracle = {}

    def generate(self, prompts, max_news, rids=None, stop_ids=(END, EOT)):
        res = []
        for k, (p, m) in enumerate(zip(prompts, max_news)):
            if self.policy == "oracle":
                txt = self.oracle.get(rids[k], "")
                res.append((self.tok.enc(txt)[:m], "stop"))
            elif self.policy == "echo":
                res.append((p[-40:][:m], "length"))
            else:
                res.append(([], "stop"))
        return res


# ----------------------------------------------------------------------------- request files
def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")
