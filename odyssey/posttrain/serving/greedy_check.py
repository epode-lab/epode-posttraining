#!/usr/bin/env python3
"""greedy_check.py URLS PROMPTS.jsonl OUT.json [--n 64] [--max-new 192]: greedy answers from a deployment, to compare parallel layouts
(tensor / expert parallel against one-GPU replicas). Same prompt layout as bench_serve.py."""
import argparse, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/opt/pt/data"); sys.path.insert(0, "/root/work/pt/data")
from ody_chat import OdyRenderer

ap = argparse.ArgumentParser(); ap.add_argument("urls"); ap.add_argument("prompts"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=64); ap.add_argument("--max-new", type=int, default=192); a = ap.parse_args()
urls = [u.rstrip("/") for u in a.urls.split(",")]; model = json.load(urllib.request.urlopen(urls[0] + "/models"))["data"][0]["id"]
R = OdyRenderer(); rows = [json.loads(l) for _, l in zip(range(a.n), open(a.prompts))]


def one(ip):
    i, r = ip
    body = dict(model=model, prompt=R.prompt([{"role": "user", "content": r["prompt"]}]), max_tokens=a.max_new, temperature=0.0, stop_token_ids=[9, 0, 4], skip_special_tokens=True, logprobs=0)
    c = json.load(urllib.request.urlopen(urllib.request.Request(urls[i % len(urls)] + "/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600))["choices"][0]
    return dict(i=i, text=c["text"], tokens=c["logprobs"]["tokens"] if c.get("logprobs") else None)


with ThreadPoolExecutor(32) as ex: out = list(ex.map(one, enumerate(rows)))
json.dump(out, open(a.out, "w")); print("saved", len(out))
