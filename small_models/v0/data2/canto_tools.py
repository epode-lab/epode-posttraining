#!/usr/bin/env python3
"""Canto 3.3B plumbing.
  init   HF_BASE_DIR V4APO_PT OUT.pt   native .pt from the released base (same 334 keys), with the controlled special-token fix:
         im_end(100265) emb+head := EOT(100257) rows; im_start(100264) emb := mean of the role-word embeddings, median norm.
  export STATE.pt HF_BASE_DIR OUT_DIR  native state -> single model.safetensors with the base release's per-key dtypes.
"""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def base_tensors(hf):
    idx = json.load(open(Path(hf) / "model.safetensors.index.json"))["weight_map"]
    out = {}
    for shard in sorted(set(idx.values())):
        with safe_open(str(Path(hf) / shard), "pt") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def init(hf, v4apo, out):
    import tiktoken
    sd = base_tensors(hf)
    ck = torch.load(v4apo, map_location="cpu", weights_only=True, mmap=True)
    assert set(sd) == set(ck["model"]), "key mismatch"
    enc = tiktoken.get_encoding("cl100k_base").encode_ordinary
    e, h = sd["emb.weight"].float(), sd["head.weight"].float()
    info = {"before": {t: [e[t].norm().item(), h[t].norm().item()] for t in (100257, 100264, 100265)}}
    e[100265], h[100265] = e[100257].clone(), h[100257].clone()
    ids = [i for w in ("assistant", "system", "assistant", " system") for i in enc(w)]
    v = e[ids].mean(0); v = v / v.norm() * e[:100000].norm(dim=1).median()
    e[100264] = v
    sd["emb.weight"], sd["head.weight"] = e.to(sd["emb.weight"].dtype), h.to(sd["head.weight"].dtype)
    info["after"] = {t: [sd["emb.weight"][t].float().norm().item(), sd["head.weight"][t].float().norm().item()] for t in (100257, 100264, 100265)}
    payload = {k: ck[k] for k in ck if k != "model"}
    payload.update(model=sd, step=0, mode="base_release_main_4cc1e85_special_token_init")
    torch.save(payload, out)
    Path(str(out) + ".INIT_CHANGE.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def export(state_pt, hf, out):
    ref = {}
    idx = json.load(open(Path(hf) / "model.safetensors.index.json"))["weight_map"]
    for shard in sorted(set(idx.values())):
        with safe_open(str(Path(hf) / shard), "pt") as f:
            for k in f.keys():
                ref[k] = f.get_slice(k).get_dtype()
    st = torch.load(state_pt, map_location="cpu", weights_only=True, mmap=True)["model"]
    DT = {"BF16": torch.bfloat16, "F32": torch.float32}
    t = {}
    for k, d in ref.items():
        x = st[k]
        t[k] = x.to(DT[d]).contiguous().clone()
        assert torch.isfinite(t[k].float()).all(), k
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    save_file(t, str(out / "model.safetensors"), metadata={"format": "pt"})
    for n in ("config.json", "configuration_epode.py", "generation_config.json", "modeling_epode.py", "tokenizer.json", "tokenizer_config.json"):
        if (Path(hf) / n).exists():
            shutil.copy(Path(hf) / n, out / n)
    print("exported", out, len(t))


if __name__ == "__main__":
    {"init": init, "export": export}[sys.argv[1]](*sys.argv[2:5])
