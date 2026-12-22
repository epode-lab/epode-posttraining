#!/usr/bin/env python3
"""Weight interpolation (checkpoint selection stage): theta = a * tuned + (1 - a) * base, per tensor, in fp32.
Special-token rows that the base never trained (Note/Verse ids 0..31; Canto 100257..100351) always keep the tuned values,
so the END/role-header fixes are not undone. usage: merge.py TUNED_HF BASE_HF ALPHA OUT_HF"""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def tensors(d):
    d = Path(d)
    files = sorted({v for v in json.load(open(d / "model.safetensors.index.json"))["weight_map"].values()}) \
        if (d / "model.safetensors.index.json").exists() and not (d / "model.safetensors").exists() else ["model.safetensors"]
    out = {}
    for fn in files:
        with safe_open(str(d / fn), "pt") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def main():
    tuned, base, a, outd = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
    T, B = tensors(tuned), tensors(base)
    assert set(T) == set(B), set(T) ^ set(B)
    canto = T["emb.weight"].shape[0] == 100352
    special = slice(100257, 100352) if canto else slice(0, 32)
    out = {}
    for k, t in T.items():
        m = (a * t.float() + (1 - a) * B[k].float())
        if k in ("emb.weight", "head.weight"):
            m[special] = t.float()[special]
        out[k] = m.to(t.dtype).contiguous()
    outd.mkdir(parents=True, exist_ok=True)
    save_file(out, str(outd / "model.safetensors"), metadata={"format": "pt"})
    for p in Path(tuned).iterdir():
        if p.suffix in (".json", ".py") and p.name != "model.safetensors.index.json":
            shutil.copy(p, outd / p.name)
    (outd / "MERGE.json").write_text(json.dumps({"tuned": tuned, "base": base, "alpha": a, "special_rows_kept_from_tuned": str(special)}))
    print("merged", outd)


if __name__ == "__main__":
    main()
