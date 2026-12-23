"""Controlled special-token init: copy the trained EOT(0) row into the never-trained assistant END(9) row (tied emb/head).
Original release untouched; writes a new HF dir. usage: make_endinit.py SRC_HF_DIR OUT_DIR"""
import sys, shutil, json, struct
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
t = load_file(str(src / "model.safetensors"))
e = t["emb.weight"]
before = e[9].float().norm().item()
e[9] = e[0].clone()
save_file(t, str(out / "model.safetensors"), metadata={"format": "pt"})
for n in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
    if (src / n).exists(): shutil.copy(src / n, out / n)
(out / "INIT_CHANGE.json").write_text(json.dumps({"source": str(src), "change": "emb.weight[9] := emb.weight[0] (END <- EOT)", "end_norm_before": before, "end_norm_after": e[9].float().norm().item()}))
print("ok", before, e[9].float().norm().item())
