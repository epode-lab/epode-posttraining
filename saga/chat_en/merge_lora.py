#!/usr/bin/env python3
"""merge_lora.py BASE_PT LORA_PT RANK OUT_PT [SCALE=1.0] (A40, 2026-12-09): merge a saved LoRA (lora_stepN.pt / lora.pt from lora_chat_v3.py or
pref_train.py: parameters '<module>.parametrizations.weight.0.A' / '.B') into the base checkpoint: W + (B @ A) * (alpha / R), alpha = 2R.
Used to evaluate intermediate LoRA snapshots without stopping training. SCALE < 1 merges a fraction of the LoRA delta
(interpolation between the base and the finetuned model)."""
import sys, torch
base, lora, R, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; SCALE = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
sd = dict(torch.load(base, map_location="cpu", mmap=True, weights_only=False)["model"]); lo = torch.load(lora, map_location="cpu")
mods = sorted({k.rsplit(".parametrizations.", 1)[0] for k in lo})
for m in mods:
    A, B = lo[m + ".parametrizations.weight.0.A"].float(), lo[m + ".parametrizations.weight.0.B"].float()
    key = m + ".weight"; sd[key] = (sd[key].float() + (B @ A) * 2.0 * SCALE).to(sd[key].dtype)
torch.save({"model": sd}, out); print("MERGED", len(mods), "modules ->", out, flush=True)
