"""Saga 7B x24q -> (1) base release-layout HF dir (single model.safetensors, Verse runtime files), (2) chat-token init
(END 9 <- EOT 0 row; roles 4/5/6 <- mean of their word embeddings rescaled to the median ordinary-row norm) as a native .pt."""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
SRC = Path("/opt/saga_import/hf_x24q"); OUT = Path("/opt/epode_runs/init/saga_base_hf"); VR = Path("/opt/epode_release/Verse-1B-Instruct")
OUT.mkdir(parents=True, exist_ok=True)
t = {}
for f in sorted(SRC.glob("model-*.safetensors")):
    t.update(load_file(str(f)))
save_file(t, str(OUT / "model.safetensors"), metadata={"format": "pt"})
cfg = json.loads((SRC / "config.json").read_text()); cfg["auto_map"] = json.loads((VR / "config.json").read_text())["auto_map"]
cfg.setdefault("rope_theta_global", 0.0); cfg.setdefault("emb_scale", None)
(OUT / "config.json").write_text(json.dumps(cfg, indent=1))
for n in ("generation_config.json",):
    shutil.copy(Path("/opt/saga_import/hf_template") / n, OUT / n)
for n in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(Path("/opt/saga_import/tok") / n, OUT / n)
for n in ("modeling_epode.py", "configuration_epode.py"):
    shutil.copy(VR / n, OUT / n)
print("base hf", len(t))
ck = torch.load("/opt/saga_import/x24q/x24q.f16.pt", map_location="cpu", weights_only=False, mmap=True)
sd = dict(ck["model"]); e = sd["emb.base.weight"].clone(); ef = e.float()
payload = json.loads(Path("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json").read_text()); payload["added_tokens"] = []
tok = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False)); enc = lambda s: tok.encode(s, add_special_tokens=False).ids
med = ef[32:].norm(dim=1).median(); info = {"end_norm_before": ef[9].norm().item(), "eot_norm": ef[0].norm().item(), "median": med.item()}
e[9] = e[0].clone()
for tid, words in {4: ["Assistant", " Assistant", "assistant", " assistant"], 6: ["System", " System", "system", " system"]}.items():
    ids = [i for w in words for i in enc(w)]
    v = ef[ids].mean(0); v = v / v.norm() * med
    info[tid] = {"ids": ids, "before": ef[tid].norm().item(), "after": v.norm().item()}
    e[tid] = v.to(e.dtype)
sd["emb.base.weight"] = e
out = {k: v for k, v in ck.items() if k != "model"}; out["model"] = sd; out["init_change"] = info
torch.save(out, "/opt/epode_runs/init/saga_base_ri.pt")
print(json.dumps(info))
