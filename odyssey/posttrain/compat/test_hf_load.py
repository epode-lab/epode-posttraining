#!/usr/bin/env python3
"""test_hf_load.py DIR [cpu|cuda]: the plain transformers path, nothing project-specific imported: AutoTokenizer + AutoModelForCausalLM
(trust_remote_code), apply_chat_template, generate. Prints the replies to an English and a Chinese prompt."""
import sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
d = sys.argv[1]; dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
t0 = time.time(); tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, torch_dtype=torch.float32 if dev == "cpu" else torch.bfloat16).to(dev).eval()
print(f"loaded {type(model).__name__} with {sum(p.numel() for p in model.parameters())/1e9:.2f}B parameters in {time.time()-t0:.0f} s; tokenizer {type(tok).__name__}, eos {tok.eos_token!r}")
for q in ("What is the capital of France? Answer in one short sentence.", "用一句话解释什么是光合作用。"):
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt").to(dev)
    t1 = time.time()
    with torch.no_grad(): out = model.generate(ids, max_new_tokens=40)
    print(f"Q: {q}\nA: {tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)!r}  ({out.shape[1]-ids.shape[1]} new tokens, {time.time()-t1:.1f} s)")
