#!/usr/bin/env python3
"""Partial merge: take IF-trained tensors only for a selected part of the network, the rest from the base.
usage: pmerge.py IF_HF BASE_HF OUT MODE   MODE: attn | ffn | lo:N | hi:N   (embedding / head / norms always from IF)"""
import json, re, shutil, sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
sys.path.insert(0, "/opt/epode_data2/code/data2")
from merge import tensors
ifd, based, out, mode = sys.argv[1:]
T, B = tensors(ifd), tensors(based)
def pick_if(k):
    m = re.search(r"blocks\.(\d+)\.", k)
    if not m: return True                      # embedding, head, final norm
    L = int(m.group(1))
    if ".n1." in k or ".n2." in k: return True
    if mode == "attn": return ".attn." in k
    if mode == "ffn": return ".ffn." in k
    if mode.startswith("lo:"): return L < int(mode[3:])
    if mode.startswith("hi:"): return L >= int(mode[3:])
    raise SystemExit("bad mode")
res = {k: (T[k] if pick_if(k) else B[k]).contiguous() for k in T}
n_if = sum(pick_if(k) for k in T)
outd = Path(out); outd.mkdir(parents=True, exist_ok=True)
save_file(res, str(outd / "model.safetensors"), metadata={"format": "pt"})
for p in Path(ifd).iterdir():
    if p.suffix in (".json", ".py") and p.name != "model.safetensors.index.json":
        shutil.copy(p, outd / p.name)
(outd / "MERGE.json").write_text(json.dumps(dict(if_model=ifd, base=based, mode=mode, if_tensors=n_if, total=len(T))))
print("PMERGE", out, mode, n_if, "/", len(T), "tensors from the IF model")
