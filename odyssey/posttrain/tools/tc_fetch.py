#!/usr/bin/env python3
"""tc_fetch.py: public function-calling data and benchmark files into /data/pt/tools/raw/<name>/ (no token; HF_HOME holds none), then prints only
their structure (keys, types, lengths), never the text.
Training: NousResearch/hermes-function-calling-v1 (Apache-2.0), Team-ACE/ToolACE (Apache-2.0), glaiveai/glaive-function-calling-v2 (Apache-2.0),
nvidia/When2Call (CC-BY-4.0: when to call, ask back or decline). Evaluation: gorilla-llm/Berkeley-Function-Calling-Leaderboard (Apache-2.0)."""
import json, os, sys
from huggingface_hub import hf_hub_download, HfApi
OUT = "/data/pt/tools/raw"
SETS = {"hermes": ("NousResearch/hermes-function-calling-v1", (".json", ".jsonl")),
        "toolace": ("Team-ACE/ToolACE", (".json", ".jsonl", ".parquet")),
        "glaive_v2": ("glaiveai/glaive-function-calling-v2", (".json", ".jsonl", ".parquet")),
        "when2call": ("nvidia/When2Call", (".json", ".jsonl", ".parquet")),
        "bfcl": ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", (".json", ".jsonl"))}


def shape(x, d=0):
    if isinstance(x, dict): return {k: shape(v, d + 1) for k, v in list(x.items())[:14]} if d < 3 else "dict"
    if isinstance(x, list): return [f"list[{len(x)}]", shape(x[0], d + 1) if x else None]
    if isinstance(x, str): return f"str[{len(x)}]"
    return type(x).__name__


api = HfApi(); man = {}
for name, (repo, exts) in SETS.items():
    try:
        info = api.dataset_info(repo, files_metadata=True)
        files = [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(exts) and (s.size or 0) < 3 * 2**30]
        if name == "bfcl": files = [f for f in files if "BFCL_v3" in f[0] and "live" not in f[0] and "multi_turn" not in f[0] and "sql" not in f[0] and "exec" not in f[0] and "rest" not in f[0].lower()]
        man[name] = dict(repo=repo, sha=info.sha, license=(info.card_data or {}).get("license") if info.card_data else None, files={})
        for f, size in files:
            p = hf_hub_download(repo, f, repo_type="dataset", revision=info.sha, local_dir=f"{OUT}/{name}"); man[name]["files"][f] = size
            try:
                if f.endswith(".parquet"):
                    import pyarrow.parquet as pq
                    t = pq.read_table(p); first = t.slice(0, 1).to_pylist()[0]; n = t.num_rows
                else:
                    head = open(p).read(1)
                    if head == "[": rows = json.load(open(p)); first = rows[0]; n = len(rows)
                    else: first = json.loads(open(p).readline()); n = sum(1 for _ in open(p))
                print(name, f, f"{size / 2**20:.1f} MiB rows", n, json.dumps(shape(first))[:500], flush=True)
            except Exception as e: print(name, f, "structure not read:", repr(e)[:120], flush=True)
    except Exception as e: print(name, "FAILED", repr(e)[:300], flush=True)
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1); print("TC_FETCH_DONE")
