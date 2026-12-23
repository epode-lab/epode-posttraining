#!/usr/bin/env python3
"""Export a native_train_sft full-state checkpoint to the HF layout of the original release (same keys, same per-key dtypes).
usage: export.py STATE.pt ORIGINAL_HF_DIR OUT_DIR"""
import json, shutil, struct, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

st_path, orig, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
f = open(orig / "model.safetensors", "rb"); n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); f.close()
head.pop("__metadata__", None)
state = torch.load(st_path, map_location="cpu", weights_only=True, mmap=True)["model"]
DT = {"BF16": torch.bfloat16, "F32": torch.float32}
tensors = {}
for k, v in head.items():
    src = "emb.base.weight" if k == "emb.weight" else k
    t = state[src]
    assert list(t.shape) == v["shape"], (k, t.shape, v["shape"])
    tensors[k] = t.to(DT[v["dtype"]]).contiguous().clone()
extra = set(state) - {("emb.base.weight" if k == "emb.weight" else k) for k in head} - {"head.weight"}
extra = {k for k in extra if not k.endswith(".ffn.load")}
assert not extra, f"state has tensors the release format lacks: {sorted(extra)[:10]}"
for k, t in tensors.items():
    assert torch.isfinite(t.float()).all(), k
out.mkdir(parents=True, exist_ok=True)
save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
    if (orig / name).exists():
        shutil.copy(orig / name, out / name)
print("exported", out, len(tensors))
