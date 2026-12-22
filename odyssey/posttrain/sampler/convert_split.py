#!/usr/bin/env python3
"""convert_split.py: Odyssey weights -> a directory the vLLM port (/opt/epode_vllm) can serve, laid out so that a post-training candidate costs
only ~3 GB and a few seconds.
  base  BASE_PT OUT_DIR            routed-expert tensors (27 GB) go to experts-*.safetensors, everything else to trunk-*.safetensors
  cand  BASE_DIR DELTA_PT OUT_DIR  hard-links the expert files of BASE_DIR and writes new trunk files: the tensors of DELTA_PT (the trained
                                   tensors saved by pt_engine.delta_state) replace the base ones; untrained trunk tensors are copied from BASE_DIR
Same content as /opt/epode_vllm/convert_to_vllm.py (parameter names of the checkpoint, emb.base.* -> emb.*, tied head dropped, dtypes unchanged).
A delta that contains routed experts is refused (use convert_to_vllm.py on a full checkpoint for that)."""
import json, os, shutil, sys
import torch
from safetensors.torch import save_file, load_file
SRC_CFG = "/opt/epode_vllm/odyssey_cur"            # config.json, configuration_epode.py, tokenizer files of a served Odyssey conversion


def is_expert(name, t):
    return t.dim() == 3 and name.endswith(("ffn.w13", "ffn.w2"))


def write(out, prefix, tensors, index):
    shard, size, n = {}, 0, 0
    def flush():
        nonlocal shard, size, n
        if shard:
            fn = f"{prefix}-{n:05d}.safetensors"; save_file(shard, f"{out}/{fn}", metadata={"format": "pt"})
            for k in shard: index[k] = fn
            n += 1; shard, size = {}, 0
    for name, t in tensors:
        shard[name] = t.contiguous(); size += t.numel() * t.element_size()
        if size >= 4 << 30: flush()
    flush()


def meta(out, index, source):
    for f in ("configuration_epode.py", "tokenizer.json", "tokenizer_config.json"): shutil.copy(f"{SRC_CFG}/{f}", out)
    c = json.load(open(f"{SRC_CFG}/config.json")); c["source_checkpoint"] = source; json.dump(c, open(f"{out}/config.json", "w"), indent=1)
    json.dump({"metadata": {}, "weight_map": index}, open(f"{out}/model.safetensors.index.json", "w"), indent=1); open(f"{out}/CONVERTED", "w").close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "base":
        src, out = sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
        sd = torch.load(src, map_location="cpu", mmap=True, weights_only=True); sd = sd.get("model", sd); index = {}
        items = [("emb." + k[len("emb.base."):] if k.startswith("emb.base.") else k, v) for k, v in sd.items() if k != "head.weight"]
        write(out, "experts", [(n, t) for n, t in items if is_expert(n, t)], index); write(out, "trunk", [(n, t) for n, t in items if not is_expert(n, t)], index)
        meta(out, index, os.path.abspath(src)); print("CONVERTED base", out, len(index), "tensors")
    else:
        base, delta, out = sys.argv[2], sys.argv[3], sys.argv[4]; os.makedirs(out, exist_ok=True)
        bi = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]; index = {}
        for fn in sorted(set(v for v in bi.values() if v.startswith("experts-"))):
            if not os.path.exists(f"{out}/{fn}"): os.link(f"{base}/{fn}", f"{out}/{fn}")
        index.update({k: v for k, v in bi.items() if v.startswith("experts-")})
        d = torch.load(delta, map_location="cpu", weights_only=True); trunk = {}
        for fn in sorted(set(v for v in bi.values() if v.startswith("trunk-"))): trunk.update(load_file(f"{base}/{fn}"))
        new = 0
        for k, v in d.items():
            assert k in trunk, f"{k}: not a trunk tensor of the base conversion (routed experts cannot come from a delta)"
            assert trunk[k].shape == v.shape and trunk[k].dtype == v.dtype, (k, trunk[k].shape, v.shape, trunk[k].dtype, v.dtype)
            trunk[k] = v; new += 1
        write(out, "trunk", list(trunk.items()), index); meta(out, index, os.path.abspath(delta)); print("CONVERTED cand", out, new, "tensors replaced of", len(trunk), "trunk tensors")
