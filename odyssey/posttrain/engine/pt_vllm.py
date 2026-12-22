#!/usr/bin/env python3
"""pt_vllm.py: a vLLM server on the trainer's own GPU as the RL sampler (colocated), with the trained weights pushed into it every round.

The in-process generator samples at ~3.5K tokens/s on the B300 (85% of a GRPO round); vLLM's paged attention, fused MoE kernel and
CUDA graphs sample many times faster. The server runs beside the trainer with a fixed share of GPU memory:
  * start(): `vllm serve MODEL_DIR` (a converted model folder, epode_vllm/convert_to_vllm.py) with the Epode plugin, dev mode on and
    the worker extension epode_vllm_ext.EpodeWeightSync; prefix caching off, so no cache from older weights is ever reused.
  * sync(model, names): the trainer's current values of the trained parameters -> one file in /dev/shm -> collective_rpc
    "epode_load": every vLLM worker copies them into its own parameters (the plugin's load_weights: same names as the checkpoints;
    under tensor / expert parallel the expert loader slices). Trunk only: 1.5B parameters, ~3 GB, a few seconds.
  * sample(prompts, k, temp, max_new): k answers per prompt as token ids (/v1/completions, return_token_ids), cut at the first stop id
    (9, 0, 4) exactly like pt_eval.generate: [(new ids before the stop, stopped by itself)].
  * check(model, prompts): greedy answers from vLLM and from the trainer's own generator on a few prompts, to catch a sync that did
    not take (identical or late divergence expected; bf16 sums differ).
  * stop(): terminates the server (the process this object started, by its own handle) and waits for it.
Config ("sampler" in an RL job): {"kind": "vllm", "model_dir": "/data/pt/vllm_models/s030", "gpu_mem": 0.3, "port": 8411,
  "max_num_seqs": 1024, "max_model_len": 4096, "conc": 256}"""
import json, os, signal, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import torch

STOP = (9, 0, 4)


def _post(url, body, timeout=3600):
    r = urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=timeout)
    return json.load(r)


class VllmSampler:
    def __init__(self, cfg, out_dir):
        self.cfg = {**dict(kind="vllm", gpu_mem=0.3, port=8411, max_num_seqs=1024, max_model_len=4096, conc=256, vllm_bin="/opt/vllm-venv/bin/vllm",
                           plugin="/data/epode_vllm/pkg", shm="/dev/shm", startup_s=1200), **cfg}
        self.url = f"http://127.0.0.1:{self.cfg['port']}"; self.out = out_dir; self.proc = None; self.n_sync = 0

    def start(self):
        c = self.cfg; env = os.environ.copy()
        env.update(VLLM_SERVER_DEV_MODE="1", HF_HUB_OFFLINE="1", PYTHONPATH=c["plugin"] + ":" + env.get("PYTHONPATH", ""),
                   VLLM_CACHE_ROOT=env.get("VLLM_CACHE_ROOT", "/data/cache/vllm"), TRITON_CACHE_DIR=env.get("TRITON_CACHE_DIR", "/data/cache/triton"))
        env.pop("CUDA_LAUNCH_BLOCKING", None)
        env["PATH"] = os.path.dirname(c["vllm_bin"]) + ":" + env.get("PATH", "/usr/bin:/bin")      # ninja for FlashInfer's first-use kernel build
        if os.path.isdir("/usr/local/cuda"): env.setdefault("CUDA_HOME", "/usr/local/cuda")
        cmd = [c["vllm_bin"], "serve", c["model_dir"], "--host", "127.0.0.1", "--port", str(c["port"]), "--served-model-name", "rl", "--trust-remote-code",
               "--dtype", "bfloat16", "--max-model-len", str(c["max_model_len"]), "--max-num-seqs", str(c["max_num_seqs"]), "--max-num-batched-tokens", "16384",
               "--gpu-memory-utilization", str(c["gpu_mem"]), "--no-enable-prefix-caching", "--seed", "0", "--generation-config", "vllm",
               "--worker-extension-cls", "epode_vllm_ext.EpodeWeightSync"]
        self.log = open(os.path.join(self.out, "vllm_server.log"), "a")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < c["startup_s"]:
            if self.proc.poll() is not None: raise RuntimeError(f"vLLM sampler exited with {self.proc.returncode}; see {self.log.name}")
            try:
                urllib.request.urlopen(self.url + "/health", timeout=5); return round(time.time() - t0, 1)
            except Exception: time.sleep(5)
        self.stop(); raise RuntimeError("vLLM sampler not ready in time")

    def sync(self, model, names):
        t0 = time.time(); names = set(names)
        sd = {n: p.detach().to("cpu") for n, p in model.named_parameters() if n in names}
        path = os.path.join(self.cfg["shm"], f"pt_rl_sync_{os.getpid()}.pt"); tmp = path + ".tmp"
        torch.save(sd, tmp); os.replace(tmp, path); t_write = time.time() - t0
        r = _post(self.url + "/collective_rpc", {"method": "epode_load", "args": [path]}, timeout=600)
        self.n_sync += 1; os.unlink(path)
        return dict(tensors=len(sd), gb=round(sum(t.numel() * t.element_size() for t in sd.values()) / 2**30, 2), write_s=round(t_write, 1),
                    load_s=round(time.time() - t0 - t_write, 1), loaded=r.get("results", r) if isinstance(r, dict) else r)

    def _one(self, ids, k, temp, max_new, top_p):
        body = dict(model="rl", prompt=list(map(int, ids)), n=k, temperature=temp, top_p=top_p, max_tokens=max_new, stop_token_ids=list(STOP),
                    skip_special_tokens=False, return_token_ids=True, seed=None)
        for attempt in range(4):
            try:
                ch = sorted(_post(self.url + "/v1/completions", body)["choices"], key=lambda c: c["index"]); break
            except Exception:
                if attempt == 3: raise
                time.sleep(5 * (attempt + 1))
        out = []
        for c in ch:
            t = list(c.get("token_ids") or []); cut = next((j for j, x in enumerate(t) if x in STOP), None)
            out.append((t[:cut] if cut is not None else t, cut is not None or c.get("finish_reason") == "stop"))
        return out

    def sample(self, prompts, k, temp, max_new, top_p=1.0):
        """prompts: list of id lists -> [(ids, stopped)] * k per prompt, prompt-major (same order as pt_eval.generate on P repeated k times)."""
        with ThreadPoolExecutor(self.cfg["conc"]) as ex:
            groups = list(ex.map(lambda p: self._one(p, k, temp, max_new, top_p), prompts))
        return [o for g in groups for o in g]

    def check(self, model, prompts, max_new=64):
        from pt_eval import generate
        a = [o[0] for o in self.sample(prompts, 1, 0.0, max_new)]; b = [ids for ids, _ in generate(model, prompts, max_new)]
        same = sum(x == y for x, y in zip(a, b))
        first = [next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))) for x, y in zip(a, b) if x != y]
        return dict(greedy_same=same, of=len(prompts), first_diff=sorted(first))

    def stop(self):
        if self.proc is None or self.proc.poll() is not None: return
        try: os.killpg(self.proc.pid, signal.SIGTERM)                   # the server's own session: the API process and its engine workers
        except ProcessLookupError: return
        try: self.proc.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL); self.proc.wait(30)
