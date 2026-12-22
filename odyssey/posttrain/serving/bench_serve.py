#!/usr/bin/env python3
"""bench_serve.py URLS PROMPTS.jsonl OUT.json [--k 8] [--n 256] [--max-new 512] [--temp 1.0] [--conc 64,128,256]

Throughput of an OpenAI-compatible deployment on the workload that matters for RL: K sampled answers per maths prompt. URLS is one
server or several replicas, comma-separated (requests are spread round-robin). Prompts are sent as token ids in the Odyssey chat layout
(no template ambiguity), via /v1/completions with n = K. For every concurrency level (prompts in flight per server): wall time, generated
tokens per second, requests per second, mean and p90 latency per request, share of answers that ended by themselves."""
import argparse, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/opt/pt/data"); sys.path.insert(0, "/root/work/pt/data")
from ody_chat import OdyRenderer


def call(url, model, ids, k, max_new, temp):
    body = dict(model=model, prompt=ids, n=k, max_tokens=max_new, temperature=temp, top_p=1.0, stop_token_ids=[9, 0, 4], skip_special_tokens=True)
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=3600))
    return time.time() - t0, r["usage"]["completion_tokens"], sum(c.get("finish_reason") == "stop" for c in r["choices"]), len(r["choices"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("urls"); ap.add_argument("prompts"); ap.add_argument("out")
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--n", type=int, default=256); ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--conc", default="32,64,128"); ap.add_argument("--model", default=None)
    a = ap.parse_args(); urls = [u.rstrip("/") for u in a.urls.split(",")]
    model = a.model or json.load(urllib.request.urlopen(urls[0] + "/models"))["data"][0]["id"]
    R = OdyRenderer(); rows = [json.loads(l) for _, l in zip(range(a.n), open(a.prompts))]
    P = [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in rows]
    res = dict(urls=urls, model=model, k=a.k, prompts=len(P), max_new=a.max_new, temp=a.temp, levels=[])
    for c in [int(x) for x in a.conc.split(",")]:
        t0 = time.time()
        with ThreadPoolExecutor(c * len(urls)) as ex:
            out = list(ex.map(lambda ip: call(urls[ip[0] % len(urls)], model, ip[1], a.k, a.max_new, a.temp), enumerate(P)))
        wall = time.time() - t0; lat = sorted(o[0] for o in out); tok = sum(o[1] for o in out)
        lv = dict(concurrency_per_server=c, wall_s=round(wall, 1), gen_tok_s=round(tok / wall), req_s=round(len(out) / wall, 2), samples_s=round(len(out) * a.k / wall, 1),
                  lat_mean_s=round(sum(lat) / len(lat), 1), lat_p90_s=round(lat[int(0.9 * len(lat)) - 1], 1), stop_share=round(sum(o[2] for o in out) / max(1, sum(o[3] for o in out)), 3),
                  mean_tokens_per_answer=round(tok / max(1, sum(o[3] for o in out)), 1))
        res["levels"].append(lv); print(json.dumps(lv), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
