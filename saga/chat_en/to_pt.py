#!/usr/bin/env python3
"""to_pt.py SAFETENSORS_DIR OUT_PT (A40, 2026-12-09): the released Saga-7B-Instruct safetensors -> {"model": state_dict} .pt, the format
flag_eval_build.build() and every A40 eval script load. Keys are already the HF-port names; tensors are kept as stored."""
import sys, torch
from safetensors.torch import load_file
sd = load_file(sys.argv[1] + "/model.safetensors")
torch.save({"model": sd}, sys.argv[2])
print("SAVED", len(sd), "tensors ->", sys.argv[2], {str(v.dtype) for v in sd.values()})
