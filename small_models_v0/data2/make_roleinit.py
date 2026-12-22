"""Controlled special-token init on top of the END fix: role headers user(4)/assistant(5)/system(6) were never trained
(norm ~20 vs ~8 for real tokens). Set each to the mean embedding of its word ("Assistant"/" System" and
"assistant"/"system" variants), rescaled to the median norm of ordinary tokens. Original release untouched.
usage: make_roleinit.py SRC_HF_DIR(endinit) OUT_DIR"""
import sys, shutil, json, sys as _s
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
_s.path.insert(0, "/opt/epode_posttrain_upgrade_20261126")
from small_models.pack_native import native_encoder
enc = native_encoder("/opt/keyframe-v12-20261106/tok/bpe49152.json")
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
t = load_file(str(src / "model.safetensors")); e = t["emb.weight"]
ef = e.float(); med = ef[32:].norm(dim=1).median()
info = {}
for tid, words in {4: ["Assistant", " Assistant", "assistant", " assistant"], 6: ["System", " System", "system", " system"]}.items():
    ids = [i for w in words for i in enc(w)]
    v = ef[ids].mean(0); v = v / v.norm() * med
    info[tid] = {"word_token_ids": ids, "norm_before": ef[tid].norm().item(), "norm_after": v.norm().item()}
    e[tid] = v.to(e.dtype)
save_file(t, str(out / "model.safetensors"), metadata={"format": "pt"})
for n in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
    if (src / n).exists(): shutil.copy(src / n, out / n)
(out / "INIT_CHANGE.json").write_text(json.dumps({"source": str(src), "change": "END<-EOT (from source) + role headers <- word embeddings", "roles": info}, indent=1))
print(json.dumps(info))
