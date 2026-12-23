#!/usr/bin/env python3
"""Fixed-protocol greedy generation for Epode-native models and HF reference models.

Requests (jsonl): {"id", "messages": [...], "max_new"}            single generation
             or   {"id", "user_turns": [...], "system"?, "max_new"} on-policy multi-turn:
                  every assistant turn is the model's own previous output.
Output (jsonl):   {"id", "outputs": [...], "finish": ["stop"|"length"|"overlong"], "ntok": [...], "stop_id": [...]}

Protocol (identical for every model): greedy, repetition_penalty 1.0, no n-gram blocking,
no forced EOS, the model's own native stop tokens only. Prompt + generation <= ctx.
"""
import argparse, importlib.util, json, os, sys, time, types
from pathlib import Path


def load_requests(path):
    return [json.loads(l) for l in open(path) if l.strip()]


# ----------------------------------------------------------------------------- Epode native
class EpodeEngine:
    def __init__(self, kind, model_dir, runtime, tokenizer, batch=128, ctx=4096):
        import torch
        self.torch = torch
        self.kind, self.batch, self.ctx = kind, batch, ctx
        pkg = "epode_rt_" + kind
        m = types.ModuleType(pkg); m.__path__ = [str(Path(runtime).parent)]; sys.modules[pkg] = m
        spec = importlib.util.spec_from_file_location(pkg + ".modeling_epode", runtime)
        rt = importlib.util.module_from_spec(spec); sys.modules[spec.name] = rt; spec.loader.exec_module(rt)
        cfg = rt.EpodeConfig.from_pretrained(model_dir, local_files_only=True)
        model, info = rt.EpodeForCausalLM.from_pretrained(model_dir, config=cfg, local_files_only=True,
                                                          torch_dtype=torch.float32, output_loading_info=True)
        bad = {k: v for k, v in info.items() if v}
        if bad:
            raise ValueError("checkpoint did not load exactly: %s" % json.dumps(bad, default=str)[:2000])
        for name, p in model.named_parameters():
            if p.is_floating_point() and p.ndim >= 2 and not name.endswith("ffn.router"):
                p.data = p.data.to(torch.bfloat16)
        self.model = model.cuda().eval()
        if kind == "canto3b":
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            self.enc = enc.encode_ordinary
            self._dec = enc.decode
            self.eot, self.end = 100257, 100265
            self.header = lambda r: [100264] + self.enc(r + "\n")
            self.ordinary = lambda i: 0 <= i < 100256
        else:
            from tokenizers import Tokenizer
            payload = json.loads(Path(tokenizer).read_text()); payload["added_tokens"] = []
            tok = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))
            self.enc = lambda t: tok.encode(t, add_special_tokens=False).ids if t else []
            self._dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
            self.eot, self.end = 0, 9
            self.header = lambda r: [{"system": 6, "user": 4, "assistant": 5}[r]] + self.enc("\n")
            self.ordinary = lambda i: 32 <= i < 49152
        self.nl = self.enc("\n")
        # GEN_TEMP > 0: sampling (on-policy data generation only; every evaluation stays greedy). Rows are independent,
        # so duplicated requests give independent samples.
        t = float(os.environ.get("GEN_TEMP", "0"))
        self.sampling = dict(do_sample=True, temperature=t, top_p=float(os.environ.get("GEN_TOP_P", "0.95"))) if t > 0 else dict(do_sample=False)

    def render(self, messages):
        ids = [self.eot]
        for m in messages:
            ids += self.header(m["role"]) + self.enc(m["content"]) + [self.end] + self.nl
        return ids + self.header("assistant")

    def decode(self, ids):
        out, body = [], []
        for i in ids:
            if self.ordinary(i):
                body.append(i)
            else:
                if body:
                    out.append(self._dec(body)); body = []
                out.append("<|ctl_%d|>" % i)
        if body:
            out.append(self._dec(body))
        return "".join(out)

    def generate(self, convs, max_new):
        """convs: list of message lists. Returns list of (text, finish, ntok, stop_id)."""
        torch = self.torch
        prompts = [self.render(c) for c in convs]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res = [None] * len(prompts)
        i = 0
        while i < len(order):
            # bucket: same-ish length, at most self.batch rows
            j = i
            while j < len(order) and j - i < self.batch and len(prompts[order[j]]) <= len(prompts[order[i]]) * 1.25 + 64:
                j += 1
            idx = order[i:j]; i = j
            T0 = max(len(prompts[k]) for k in idx)
            budget = min(max_new, self.ctx - T0)
            if budget <= 0:
                for k in idx:
                    res[k] = ("", "overlong", 0, None)
                continue
            ids = torch.full((len(idx), T0), self.eot, dtype=torch.long)
            am = torch.zeros((len(idx), T0), dtype=torch.long)
            for r, k in enumerate(idx):
                p = prompts[k]; ids[r, T0 - len(p):] = torch.tensor(p); am[r, T0 - len(p):] = 1
            out = None
            for _try in range(20):
                try:
                    with torch.inference_mode():
                        if len(idx) <= self.batch or _try == 0:
                            out = self.model.generate(input_ids=ids.cuda(), attention_mask=am.cuda(), max_new_tokens=budget,
                                                      eos_token_id=[self.end, self.eot], pad_token_id=self.eot,
                                                      repetition_penalty=1.0, no_repeat_ngram_size=0, use_cache=True, **self.sampling)
                        else:  # retry in halves after an out-of-memory on the shared GPU (greedy: rows are independent)
                            parts = []
                            for h in range(0, len(idx), max(1, len(idx) // 2 ** min(_try, 4))):
                                sl = slice(h, h + max(1, len(idx) // 2 ** min(_try, 4)))
                                parts.append(self.model.generate(input_ids=ids[sl].cuda(), attention_mask=am[sl].cuda(), max_new_tokens=budget,
                                                                 eos_token_id=[self.end, self.eot], pad_token_id=self.eot,
                                                                 repetition_penalty=1.0, no_repeat_ngram_size=0, use_cache=True,
                                                                 **self.sampling).cpu())
                            w = max(p.shape[1] for p in parts)
                            out = torch.cat([torch.nn.functional.pad(p, (0, w - p.shape[1]), value=self.eot) for p in parts])
                    break
                except torch.OutOfMemoryError:
                    import gc, time as _t
                    gc.collect(); torch.cuda.empty_cache(); _t.sleep(30)
            if out is None:
                raise RuntimeError("persistent out-of-memory")
            gen = out[:, T0:].tolist()
            del out
            torch.cuda.empty_cache()  # shared GPU: give cached blocks back between batches
            for r, k in enumerate(idx):
                g = gen[r]
                stop = next((t for t, x in enumerate(g) if x in (self.end, self.eot)), None)
                if stop is None:
                    res[k] = (self.decode(g), "length", len(g), None)
                else:
                    res[k] = (self.decode(g[:stop]), "stop", stop + 1, g[stop])
        return res


# ----------------------------------------------------------------------------- Saga 7B (native ids, vLLM backend)
SAGA_VPLUG = "/opt/saga_import/vplug"
SAGA_TOK = "/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"


class SagaEngine(EpodeEngine):
    """Same protocol and token-id rendering as EpodeEngine (Verse chat layout, 65536 vocabulary), but the forward pass
    runs in vLLM through the epode_vllm plugin (Saga 7B is too slow under HF generate). Greedy unless GEN_TEMP > 0."""

    def __init__(self, model_dir, batch=128, ctx=4096):
        from vllm import LLM, SamplingParams
        from tokenizers import Tokenizer
        self.SP, self.ctx, self.batch = SamplingParams, ctx, batch
        payload = json.loads(Path(SAGA_TOK).read_text()); payload["added_tokens"] = []
        tok = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))
        self.enc = lambda t: tok.encode(t, add_special_tokens=False).ids if t else []
        self._dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
        self.eot, self.end = 0, 9
        self.header = lambda r: [{"system": 6, "user": 4, "assistant": 5}[r]] + self.enc("\n")
        self.ordinary = lambda i: 32 <= i < 65536
        self.nl = self.enc("\n")
        self.temp = float(os.environ.get("GEN_TEMP", "0"))
        self.top_p = float(os.environ.get("GEN_TOP_P", "0.95")) if self.temp > 0 else 1.0
        kv = float(os.environ.get("SAGA_KV_GB", "48"))
        import torch
        tot = torch.cuda.get_device_properties(0).total_memory / 2**30
        util = min(0.9, (kv + 28.0) / tot)   # vLLM's startup check wants util*total free even with a fixed KV size (shared GPU)
        self.llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=ctx, seed=1234, enable_prefix_caching=True,
                       attention_backend="TRITON_ATTN", kv_cache_memory_bytes=int(kv * 2**30), gpu_memory_utilization=util,
                       max_num_seqs=int(os.environ.get("VLLM_MAX_SEQS", "256")),
                       max_num_batched_tokens=int(os.environ.get("VLLM_BATCH_TOKENS", "16384")), disable_log_stats=True,
                       skip_tokenizer_init=True)

    def generate(self, convs, max_new):
        prompts = [self.render(c) for c in convs]
        res, live, sps = [None] * len(prompts), [], []
        for k, p in enumerate(prompts):
            budget = min(max_new, self.ctx - len(p))
            if budget <= 0:
                res[k] = ("", "overlong", 0, None); continue
            live.append(k)
            sps.append(self.SP(temperature=self.temp, top_p=self.top_p, max_tokens=budget, repetition_penalty=1.0,
                               stop_token_ids=[self.end, self.eot], detokenize=False,
                               **({} if self.temp > 0 else {"seed": 1234})))
        if live:
            outs = self.llm.generate([{"prompt_token_ids": prompts[k]} for k in live], sps, use_tqdm=False)
            for k, o in zip(live, outs):
                g = list(o.outputs[0].token_ids)
                stop = next((t for t, x in enumerate(g) if x in (self.end, self.eot)), None)
                if stop is None:
                    res[k] = (self.decode(g), "length", len(g), None)
                else:
                    res[k] = (self.decode(g[:stop]), "stop", stop + 1, g[stop])
        return res


# ----------------------------------------------------------------------------- vLLM reference models
class VLLMEngine:
    def __init__(self, model_dir, chat_kwargs=None, gpu_util=0.25, ctx=8192):
        # the shared DeepGEMM JIT cache on this pod is corrupted; FP8 GEMMs fall back to vLLM's other kernels
        os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        self.SP = SamplingParams
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.chat_kwargs = chat_kwargs or {}
        self.ctx = ctx = int(os.environ.get("VLLM_CTX", ctx))  # e.g. 4096 for models trained at 4k (Saga)
        self.llm = LLM(model=model_dir, dtype="bfloat16", gpu_memory_utilization=gpu_util, max_model_len=ctx,
                       seed=1234, enable_prefix_caching=True, attention_backend="TRITON_ATTN",
                       max_num_seqs=int(os.environ.get("VLLM_MAX_SEQS", "512")),
                       max_num_batched_tokens=int(os.environ.get("VLLM_BATCH_TOKENS", "16384")),
                       disable_log_stats=os.environ.get("VLLM_LOG_STATS", "0") != "1",
                       **({"kv_cache_dtype": os.environ["VLLM_KV_DTYPE"]} if os.environ.get("VLLM_KV_DTYPE") else {}),
                       # fixed KV size skips memory profiling, which misreads other jobs' memory growth on the shared GPU
                       **({"kv_cache_memory_bytes": int(float(os.environ["VLLM_KV_GB"]) * 2**30)} if os.environ.get("VLLM_KV_GB") else {}))

    def generate(self, convs, max_new):
        prompts = [self.tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False, **self.chat_kwargs) for c in convs]
        toks = [self.tok(p, add_special_tokens=False).input_ids for p in prompts]
        res = [None] * len(convs)
        live, sps = [], []
        for k, t in enumerate(toks):
            budget = min(max_new, self.ctx - len(t))
            if budget <= 0:
                res[k] = ("", "overlong", 0, None)
            else:
                live.append(k); sps.append(self.SP(temperature=0.0, max_tokens=budget, repetition_penalty=1.0, seed=1234))
        if live:
            outs = self.llm.generate([{"prompt_token_ids": toks[k]} for k in live], sps, use_tqdm=False)
            for k, o in zip(live, outs):
                c = o.outputs[0]
                fin = "stop" if c.finish_reason == "stop" else "length"
                res[k] = (c.text, fin, len(c.token_ids), c.stop_reason)
        return res


    def stream(self, convs, ids, max_new, on_done):
        """Continuous generation through the engine loop: every finished request is handed to on_done at once,
        so nothing waits for a chunk's slowest member (long reasoning outputs have a heavy length tail)."""
        eng = self.llm.llm_engine
        n_live = 0
        for rid, c in zip(ids, convs):
            t = self.tok(self.tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False, **self.chat_kwargs),
                         add_special_tokens=False).input_ids
            budget = min(max_new, self.ctx - len(t))
            if budget <= 0:
                on_done(rid, ("", "overlong", 0, None)); continue
            eng.add_request(str(rid), {"prompt_token_ids": t},
                            self.SP(temperature=0.0, max_tokens=budget, repetition_penalty=1.0, seed=1234))
            n_live += 1
        while n_live:
            for o in eng.step():
                if o.finished:
                    c = o.outputs[0]
                    on_done(o.request_id, (c.text, "stop" if c.finish_reason == "stop" else "length", len(c.token_ids), c.stop_reason))
                    n_live -= 1


def run(engine, reqs, out_path):
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path) if l.strip()}
    reqs = [r for r in reqs if r["id"] not in done]
    t0 = time.time()
    with open(out_path, "a") as f:
        by_budget = {}
        for r in reqs:
            by_budget.setdefault(r.get("max_new", 1024), []).append(r)
        for max_new, group in sorted(by_budget.items()):
            # one-turn "user_turns" requests run through the continuous single-turn path (no per-turn waves)
            single, multi = [], []
            for r in group:
                if "messages" in r:
                    single.append(r)
                elif len(r["user_turns"]) == 1:
                    msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + [{"role": "user", "content": r["user_turns"][0]}]
                    single.append(dict(r, messages=msgs))
                else:
                    multi.append(r)
            # chunks keep partial progress on disk
            CH = int(os.environ.get("GEN_CHUNK", "8192"))
            if single and os.environ.get("GEN_STREAM") == "1" and hasattr(engine, "stream"):
                def done(rid, res):
                    txt, fin, n, sid = res
                    f.write(json.dumps({"id": rid, "outputs": [txt], "finish": [fin], "ntok": [n], "stop_id": [sid]},
                                       ensure_ascii=False) + "\n"); f.flush()
                engine.stream([r["messages"] for r in single], [r["id"] for r in single], max_new, done)
                single = []
            for s in range(0, len(single), CH):
                chunk = single[s:s + CH]
                outs = engine.generate([r["messages"] for r in chunk], max_new)
                for r, (txt, fin, n, sid) in zip(chunk, outs):
                    f.write(json.dumps({"id": r["id"], "outputs": [txt], "finish": [fin], "ntok": [n], "stop_id": [sid]},
                                       ensure_ascii=False) + "\n")
                f.flush()
            for s in range(0, len(multi), CH):
                chunk = multi[s:s + CH]
                hist = [([{"role": "system", "content": r["system"]}] if r.get("system") else []) for r in chunk]
                rec = [{"id": r["id"], "outputs": [], "finish": [], "ntok": [], "stop_id": []} for r in chunk]
                nt = max(len(r["user_turns"]) for r in chunk)
                for t in range(nt):
                    act = [k for k, r in enumerate(chunk) if t < len(r["user_turns"])]
                    for k in act:
                        hist[k].append({"role": "user", "content": chunk[k]["user_turns"][t]})
                    outs = engine.generate([hist[k] for k in act], max_new)
                    for k, (txt, fin, n, sid) in zip(act, outs):
                        hist[k].append({"role": "assistant", "content": txt})
                        rec[k]["outputs"].append(txt); rec[k]["finish"].append(fin)
                        rec[k]["ntok"].append(n); rec[k]["stop_id"].append(sid)
                for x in rec:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
                f.flush()
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["epode", "vllm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="note05b")
    ap.add_argument("--runtime")
    ap.add_argument("--tokenizer", default="/opt/keyframe-v12-20261106/tok/bpe49152.json")
    ap.add_argument("--chat-kwargs", default="{}")
    ap.add_argument("--gpu-util", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--requests", nargs="+", required=True)
    ap.add_argument("--outs", nargs="+", required=True)
    a = ap.parse_args()
    if a.engine == "epode" and a.kind == "saga7b":
        if os.environ.get("SAGA_VLLM_REEXEC") != "1":   # vLLM lives in its own venv; the plugin must be on PYTHONPATH
            env = dict(os.environ, SAGA_VLLM_REEXEC="1", VLLM_USE_DEEP_GEMM="0",
                       PYTHONPATH=SAGA_VPLUG + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
            os.execve("/opt/vllm-venv/bin/python", ["/opt/vllm-venv/bin/python", os.path.abspath(__file__)] + sys.argv[1:], env)
        eng = SagaEngine(a.model, batch=a.batch)
    elif a.engine == "epode":
        eng = EpodeEngine(a.kind, a.model, a.runtime, a.tokenizer, batch=a.batch)
    else:
        eng = VLLMEngine(a.model, json.loads(a.chat_kwargs), a.gpu_util)
    for rq, op in zip(a.requests, a.outs):
        dt = run(eng, load_requests(rq), op)
        print(json.dumps({"requests": rq, "seconds": round(dt, 1)}), flush=True)


if __name__ == "__main__":
    main()
