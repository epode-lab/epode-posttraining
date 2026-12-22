#!/usr/bin/env python3
"""test_vllm_sampler.py MODEL_DIR [GPU_MEM]: the colocated RL sampler on its own (no trainer): start the server, sample, push the trunk
tensors of the model folder back in through collective_rpc (values unchanged, so greedy answers must stay identical), push a scaled
copy of one norm weight and read it back, then stop. Prints timings and PASS / FAIL lines."""
import json, os, sys, time
import torch
from safetensors.torch import load_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/data/pt/data")
from pt_vllm import VllmSampler, _post
from ody_chat import OdyRenderer

md = sys.argv[1]; gm = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25; out = "/data/pt/logs/vllm_sampler_test"; os.makedirs(out, exist_ok=True)
R = OdyRenderer(); P = [R.prompt([{"role": "user", "content": q}]) for q in ["What is 17 * 23?", "Write a Python function that reverses a string.", "Name three prime numbers above 50.", "解释一下什么是光合作用。"]]
s = VllmSampler(dict(model_dir=md, gpu_mem=gm, port=8419), out); t = s.start(); print("up after", t, "s", flush=True)
try:
    a = [o[0] for o in s.sample(P, 1, 0.0, 48)]; print("greedy:", [R.reply_text(x)[:60] for x in a], flush=True)
    t0 = time.time(); o = s.sample(P * 64, 8, 1.0, 256); dt = time.time() - t0; n = sum(len(x) for x, _ in o)
    print(f"sampled {len(o)} answers, {n} tokens in {dt:.1f} s = {n / dt:.0f} tok/s, stopped {sum(st for _, st in o) / len(o):.2f}", flush=True)
    trunk = {}
    for f in sorted(os.listdir(md)):
        if f.startswith("trunk") and f.endswith(".safetensors"): trunk.update(load_file(os.path.join(md, f)))
    path = "/dev/shm/test_sync.pt"; torch.save(trunk, path)
    t0 = time.time(); r = _post(s.url + "/collective_rpc", {"method": "epode_load", "args": [path]}, 600); print("sync", len(trunk), "tensors in", round(time.time() - t0, 1), "s:", json.dumps(r)[:200], flush=True)
    b = [o[0] for o in s.sample(P, 1, 0.0, 48)]; print("PASS same greedy after identity sync" if a == b else "FAIL greedy changed after identity sync", flush=True)
    nm = "blocks.5.n1.weight"; before = _post(s.url + "/collective_rpc", {"method": "epode_param_sum", "args": [nm]})
    torch.save({nm: trunk[nm] * 2}, path); _post(s.url + "/collective_rpc", {"method": "epode_load", "args": [path]})
    after = _post(s.url + "/collective_rpc", {"method": "epode_param_sum", "args": [nm]}); print("param sum before / after x2:", json.dumps(before)[:120], json.dumps(after)[:120], flush=True)
    torch.save({nm: trunk[nm]}, path); _post(s.url + "/collective_rpc", {"method": "epode_load", "args": [path]})
    c = [o[0] for o in s.sample(P, 1, 0.0, 48)]; print("PASS restored" if c == a else "FAIL not restored", flush=True); os.unlink(path)
finally:
    s.stop(); print("stopped", flush=True)
