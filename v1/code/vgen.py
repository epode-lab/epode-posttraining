"""vgen.py — drop-in replacement for onpolicy_gen.gen() that samples through a local vLLM server (serve_small.sh) with continuous
batching. Same inputs and outputs: prompts are token-id lists from chat_render, the result is [(text, stopped, n_tokens)].
Same sampling rule: temperature T with top-p 0.95, or greedy; stop at the renderer's stop ids; at most max_new tokens.
vrun.py patches onpolicy_gen.gen with it and replaces the HF model load, so if_round.py sample / onpolicy_gen.py keep their own
checks, flags and output files unchanged."""
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = os.environ.get("VGEN_URL", "http://127.0.0.1:8411/v1/completions")


def _one(ids, max_new, sample, stop_ids):
    body = dict(model="m", prompt=ids, max_tokens=max_new, temperature=float(sample or 0.0), top_p=0.95 if sample else 1.0,
                stop_token_ids=list(stop_ids), skip_special_tokens=True)
    for t in range(6):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600).read())
            c = r["choices"][0]
            return c["text"], c["finish_reason"] == "stop", int(r["usage"]["completion_tokens"])
        except Exception as e:
            time.sleep(5 * (t + 1)); err = e
    raise RuntimeError(f"vgen request failed: {err!r}")


def gen(model, R, prompts, max_new, bs, dev, sample=None):
    t0 = time.time(); out = [None] * len(prompts)
    with ThreadPoolExecutor(int(os.environ.get("VGEN_CONC", "384"))) as ex:
        futs = {ex.submit(_one, p, max_new, sample, R.stop_ids): i for i, p in enumerate(prompts)}
        for k, f in enumerate(futs):
            out[futs[f]] = f.result()
            if k and k % 2000 == 0:
                print(f"gen {k}/{len(prompts)} rows, {k / (time.time() - t0):.1f} rows/s", flush=True)
    print(f"gen done {len(prompts)} rows in {time.time() - t0:.0f}s", flush=True)
    return out


class _Stub:
    def to(self, *a, **k): return self
    def eval(self): return self
