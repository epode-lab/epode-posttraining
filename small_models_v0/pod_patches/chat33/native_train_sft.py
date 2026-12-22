#!/usr/bin/env python3
"""Isolated, resumable native SFT for Epode Note/Verse/Canto.

--config RUN.json is CPU-only validation. --execute requires an unexpired admission
from the shared GPU controller. No daemon, GPU process, or original trainer is changed.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib
import json
import os
import queue
import random
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

class StopRequest:
    def __init__(self):
        self.reason = None

    def request(self, reason):
        if self.reason is None:
            self.reason = str(reason)

    def signal(self, number, _frame):
        self.request(signal.Signals(number).name)


def install_stop_handlers(stop):
    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        previous[sig] = signal.signal(sig, stop.signal)
    return previous


# The CLI may receive a scheduler signal even while importing numpy/contracts.
# Installing here is deliberately limited to execution as a script; importing
# this module for CPU tests/other tools never changes their signal handlers.
_ENTRY_STOP = StopRequest() if __name__ == "__main__" and "--execute" in sys.argv else None
_ENTRY_HANDLERS = install_stop_handlers(_ENTRY_STOP) if _ENTRY_STOP else None

import numpy as np

from contracts import EpochSampler, NATIVE, lr_multiplier, preflight, require_local, sha256_file, validate_config, validate_gpu_admission

ARTIFACT_LOCK_PROTOCOL = "epode-run-artifacts-v1"


@contextlib.contextmanager
def artifact_lock(out):
    out = require_local(out)
    out.mkdir(parents=True, exist_ok=True)
    handle = (out / ".artifact.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        handle.close()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def pre_gpu_yield(stop, config, admission):
    """Commit evidence for a restart without state ONLY before CUDA initializes.

    `admission` must be the result of validate_gpu_admission. No torch import is
    performed to make the check; an already imported torch must prove its state.
    After CUDA initializes the caller must use the full-state checkpoint path.
    """
    if time.time() >= admission["expires_at_unix"]:
        stop.request("admission_expired")
    if stop.reason is None:
        return False
    imported = sys.modules.get("torch")
    if imported is not None:
        initialized = imported.cuda.is_initialized()
        if not isinstance(initialized, bool):
            raise ValueError("Unable to prove CUDA initialization state")
        if initialized:
            return False
    queue_job_id = admission.get("queue_job_id")
    if not isinstance(queue_job_id, str) or not queue_job_id:
        raise ValueError("A pre-GPU yield requires the validated queue attempt ID")
    receipt_path = os.environ.get("EPODE_PRE_GPU_YIELD_FILE")
    if not receipt_path:
        raise ValueError("Controller must provide EPODE_PRE_GPU_YIELD_FILE")
    path = require_local(receipt_path)
    if not path.is_absolute() or not path.parent.is_dir() or path.exists():
        raise ValueError("Pre-GPU receipt must be a new attempt path in an existing local directory")
    atomic_json(path, {"schema": "epode-pre-gpu-yield-v1", "run_id": config["run_id"],
                      "config_sha256": admission["config_sha256"], "queue_job_id": queue_job_id,
                      "cuda_initialized": False, "reason": stop.reason})
    return True


class Packed:
    def __init__(self, root):
        root = Path(root)
        self.meta = json.loads((root / "meta.json").read_text())
        self.n, self.seq = self.meta["rows"], self.meta["seq"]
        shape = (self.n, self.seq + 1)
        self.rows = np.memmap(root / "rows.bin", np.uint32, "r", shape=shape)
        self.mask = np.memmap(root / "mask.bin", np.uint8, "r", shape=shape)
        self.turn = np.memmap(root / "turn.bin", np.uint16, "r", shape=shape) if (root / "turn.bin").exists() else None


class StepPrefetch:
    """Each queued optimizer step carries its own post-consumption sampler state."""
    def __init__(self, data, micro, accum, sampler, native, torch, depth=2):
        self.data, self.micro, self.accum, self.sampler = data, micro, accum, sampler
        self.native, self.torch = native, torch
        self.queue = queue.Queue(maxsize=max(1, depth))
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def put(self, value):
        while not self.halt.is_set():
            try:
                self.queue.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def run(self):
        try:
            while not self.halt.is_set():
                batches, valid = [], 0
                for _ in range(self.accum):
                    idx = np.sort(self.sampler.take(self.micro))
                    ids = np.asarray(self.data.rows[idx], np.int64)
                    mask = np.asarray(self.data.mask[idx], np.bool_)
                    x, y = ids[:, :-1], np.where(mask[:, 1:], ids[:, 1:], -100)
                    offsets = self.offsets(x)
                    valid += int((y != -100).sum())
                    batches.append((self.torch.from_numpy(x).pin_memory(), self.torch.from_numpy(y).pin_memory(),
                                    self.torch.from_numpy(offsets).pin_memory(), int(np.diff(offsets).max())))
                if valid == 0:
                    raise ValueError("Optimizer step contains no assistant targets")
                self.put((batches, valid, self.sampler.state_dict()))
        except BaseException as exc:
            self.put(exc)

    def offsets(self, x):
        b, t = x.shape
        bounds = []
        for r in range(b):
            e = np.flatnonzero(x[r] == self.data.meta["eot_id"])
            starts = e[np.r_[True, np.diff(e) > 1]] if e.size else e
            starts = np.unique(np.r_[0, starts, t])
            bounds.extend((r * t + starts[:-1]).tolist())
        return np.asarray(bounds + [b * t], dtype=np.int32)

    def get(self):
        value = self.queue.get()
        if isinstance(value, BaseException):
            raise RuntimeError("Native data prefetch failed") from value
        return value

    def close(self):
        self.halt.set()
        self.thread.join(timeout=10)


def validate_model_architecture(model, c, kind):
    expected = NATIVE[kind]
    emb = model.emb.base.weight if hasattr(model.emb, "base") else model.emb.weight
    if c.seq != expected["seq"] or emb.shape[0] != expected["vocab_size"] or model.head.weight.shape[0] != expected["vocab_size"]:
        raise ValueError("Loaded checkpoint architecture does not match the native token contract")
    if kind in ("note05b", "verse1b", "saga7b") and model.head.weight is not emb:
        raise ValueError("Note/Verse must retain tied input/output embeddings")
    if kind == "canto3b" and model.head.weight is emb:
        raise ValueError("Canto must retain its untied output head")
    return emb


def _evaluate(model, shadow, data, c, native, torch, rows, micro=1, ce_chunk=256):
    """One hidden-state pass; exact CE with native softcap, assistant/end/turn slices."""
    F = torch.nn.functional
    sums = {"assistant": 0.0, "end": 0.0, "body": 0.0, "multiturn": 0.0}
    counts = {key: 0 for key in sums}
    ends_correct = 0
    model.eval()
    with torch.no_grad(), shadow.on(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, min(rows, data.n), micro):
            ids = np.asarray(data.rows[i:i + micro], np.int64)
            mask = np.asarray(data.mask[i:i + micro], np.bool_)
            x, y = ids[:, :-1], np.where(mask[:, 1:], ids[:, 1:], -100)
            b, t = x.shape
            offsets = []
            for r in range(b):
                st = np.unique(np.r_[0, native.doc_starts(x[r], data.meta["eot_id"]), t])
                offsets.extend((r * t + st[:-1]).tolist())
            offsets = np.asarray(offsets + [b * t], np.int32)
            xx, yy, mk = native.to_dev((torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(offsets), int(np.diff(offsets).max())), c)
            hidden = model.hidden(xx, mk).reshape(-1, c.d)
            keep = yy.reshape(-1) != -100
            h, target = hidden[keep], yy.reshape(-1)[keep]
            turns = None
            if data.turn is not None:
                ts = np.asarray(data.turn[i:i + micro, 1:], np.int64).reshape(-1)
                turns = torch.from_numpy(ts).to(device=xx.device)[keep]
            for start in range(0, len(target), ce_chunk):
                sl = slice(start, start + ce_chunk)
                labels = target[sl]
                logits = F.linear(h[sl].to(torch.bfloat16), model.head.weight.to(torch.bfloat16)).float()
                if c.softcap > 0:
                    logits = c.softcap * torch.tanh(logits / c.softcap)
                ce = F.cross_entropy(logits, labels, reduction="none")
                is_end = labels == data.meta["end_id"]
                categories = {"assistant": torch.ones_like(is_end), "end": is_end, "body": ~is_end}
                if turns is not None:
                    categories["multiturn"] = turns[sl] >= 2
                for key, selected in categories.items():
                    sums[key] += float(ce[selected].sum())
                    counts[key] += int(selected.sum())
                ends_correct += int(((logits.argmax(-1) == labels) & is_end).sum())
    model.train()
    result = {key + "_nll": sums[key] / counts[key] if counts[key] else None for key in sums}
    result.update(counts=counts, end_top1=ends_correct / counts["end"] if counts["end"] else None,
                  multiturn_annotation_available=data.turn is not None,
                  validation_rows=min(rows, data.n))
    return result


def evaluate(model, shadow, data, c, native, torch, rows, micro=1, ce_chunk=256):
    # Repeated validation after a resume must not change training RNG/router statistics.
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    was_training = model.training
    loads = [(b.ffn.load, b.ffn.load.clone()) for b in model.blocks if b.is_moe]
    try:
        return _evaluate(model, shadow, data, c, native, torch, rows, micro, ce_chunk)
    finally:
        with torch.no_grad():
            for live, saved in loads:
                live.copy_(saved)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state_all(rng[3])
        model.train(was_training)


def run(config, report, admission, config_path, resume_override=None, *, stop):
    # All GPU-capable imports are downstream of the admission check in main().
    if pre_gpu_yield(stop, config, admission):
        return 75
    import torch
    if pre_gpu_yield(stop, config, admission):
        return 75
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    repo = Path(config["repo_root"])
    sys.path[:0] = [str(repo / "runs17/chat"), str(repo), str(Path(__file__).resolve().parents[1]),
                    "/opt/omni-tide-20261102/source/kfv3", "/opt/omni-tide-20261102/source/ace"]
    import train_chat as native
    from kf13_opt import NorMuon
    if pre_gpu_yield(stop, config, admission):
        return 75
    K, backend = native.K, native.backend
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "events.jsonl", "a", buffering=1)
    def emit(event, **fields):
        row = {"utc_unix": time.time(), "event": event, "run_id": config["run_id"], **fields}
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True)
    backend.enable_fa4()
    if config.get("compile", True):
        K.newton_schulz = torch.compile(K.newton_schulz, dynamic=True)
    checkpoint_path = resume_override or config.get("resume")
    latest_path = out / "LATEST.json"
    if latest_path.exists():
        latest = json.loads(latest_path.read_text())
        if not checkpoint_path or Path(checkpoint_path).resolve() != Path(latest["path"]).resolve():
            raise ValueError("Existing run has a committed state; resume its LATEST pointer or choose a new output directory")
    if checkpoint_path:
        require_local(checkpoint_path)
        receipt = json.loads(Path(str(checkpoint_path) + ".receipt.json").read_text())
        if receipt.get("schema") != "epode-full-state-receipt-v1" or receipt.get("bytes") != Path(checkpoint_path).stat().st_size or receipt.get("sha256") != sha256_file(checkpoint_path):
            raise ValueError("Resume checkpoint full readback receipt mismatch")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True) if checkpoint_path else None
    if state is not None:
        if state.get("schema") != "epode-full-sft-state-v1" or state.get("training_fingerprint") != report["training_fingerprint"]:
            raise ValueError("Resume checkpoint does not match this code/config/data release")
        if state.get("torch_version") != str(torch.__version__):
            raise ValueError("PyTorch version changed; exact resume is not established")
    load_path = checkpoint_path or config["init"]
    if config.get("model_adapter"):
        adapter = importlib.import_module(config["model_adapter"])
        if pre_gpu_yield(stop, config, admission):
            log.close()
            return 75
        model, c, meta = adapter.load_model(config["kind"], load_path, str(repo))
    else:
        if pre_gpu_yield(stop, config, admission):
            log.close()
            return 75
        model, c, meta = native.load(config["kind"], load_path)
    eot = NATIVE[config["kind"]]["eot_id"]
    if K.EOT != eot:
        raise ValueError("Native attention EOT differs from dataset")
    emb_weight = validate_model_architecture(model, c, config["kind"])
    if config.get("compile", True):
        for block in model.blocks:
            block.compile(dynamic=False)
    muon, router, flat = [], [], []
    for name, p in model.named_parameters():
        if name.startswith(("emb", "head")):
            continue
        (router if name.endswith("router") else muon if p.dim() >= 2 else flat).append(p)
    om = NorMuon(muon, lr=config["lr"], orthogonalize=K.newton_schulz)
    ag = [dict(params=[emb_weight], lr=config["emb_lr"], weight_decay=0.0),
          dict(params=router, lr=config["lr"] * config.get("router_lr_multiplier", 0.1), weight_decay=0.0),
          dict(params=flat, lr=config.get("flat_lr") or config["lr"], weight_decay=0.0)]
    if model.head.weight is not emb_weight:
        ag.append(dict(params=[model.head.weight], lr=config["emb_lr"], weight_decay=0.0))
    oa = torch.optim.AdamW(ag, betas=(0.9, 0.95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups
    base_lrs = [g["lr"] for g in groups]
    step = 0 if state is None else int(state["step"])
    if step >= config["steps"]:
        emit("already_complete", step=step)
        return 0
    if state is not None:
        om.load_state_dict(state["optimizers"]["normuon"])
        oa.load_state_dict(state["optimizers"]["adamw"])
        base_lrs = state["base_lrs"]
    shadow = K.Shadow(model)
    data, val = Packed(config["data"]), Packed(str(config["data"]) + "_val")
    sampler = EpochSampler(data.n, config["seed"], state["sampler"] if state else None)
    consumed_state = sampler.state_dict()
    checkpoint_generation = int(state.get("checkpoint_generation", 0)) if state else 0
    if state is not None:
        random.setstate(state["rng"]["python"])
        nr = state["rng"]["numpy"]
        np.random.set_state((nr["generator"], np.asarray(nr["keys"], np.uint32), nr["position"], nr["has_gauss"], nr["cached_gaussian"]))
        torch.set_rng_state(state["rng"]["torch_cpu"])
        torch.cuda.set_rng_state_all(state["rng"]["torch_cuda"])
    del state
    atomic_json(out / "run_manifest.json", {"artifact_lock_protocol": ARTIFACT_LOCK_PROTOCOL,
                "config": config, "preflight": report, "admission": admission,
                "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda, "start_step": step})
    producer = StepPrefetch(data, config["micro"], config["accum"], sampler, native, torch, config.get("prefetch_depth", 2))
    moes = [b.ffn for b in model.blocks if b.is_moe]
    started = last_log = time.monotonic()
    seen = supervised = 0
    last_saved = -1
    emit("start", step=step, total_steps=config["steps"], parameters=sum(p.numel() for p in model.parameters()),
         full_state_resume=bool(checkpoint_path), dataset_rows=data.n)

    def save(reason):
        nonlocal last_saved, checkpoint_generation
        torch.cuda.synchronize()
        def tensor_bytes(value):
            if torch.is_tensor(value):
                return value.numel() * value.element_size()
            if isinstance(value, dict):
                return sum(tensor_bytes(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return sum(tensor_bytes(v) for v in value)
            return 0
        estimated = tensor_bytes(model.state_dict()) + tensor_bytes(om.state_dict()) + tensor_bytes(oa.state_dict())
        reserve = int(config.get("min_free_gib", 100) * 2**30)
        if shutil.disk_usage(out).free < estimated + reserve:
            raise OSError("Insufficient local space for a full state plus the shared-workload disk reserve")
        # Full fp32 masters, not bf16 exports, are necessary to continue optimizer state.
        model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        nr = np.random.get_state()
        numpy_rng = {"generator": nr[0], "keys": nr[1].tolist(), "position": nr[2], "has_gauss": nr[3], "cached_gaussian": nr[4]}
        saved_sampler = dict(consumed_state, permutation=torch.from_numpy(consumed_state["permutation"]).clone())
        generation = checkpoint_generation + 1
        payload = {"schema": "epode-full-sft-state-v1", "model": model_state, "cfg": meta["cfg"], "rope": meta.get("rope"),
                   "kind": config["kind"], "step": step, "mode": "chat_sft", "training_fingerprint": report["training_fingerprint"],
                   "torch_version": str(torch.__version__), "args": config, "base_lrs": base_lrs,
                   "optimizers": {"normuon": om.state_dict(), "adamw": oa.state_dict()}, "sampler": saved_sampler,
                   "rng": {"python": random.getstate(), "numpy": numpy_rng, "torch_cpu": torch.get_rng_state(),
                   "torch_cuda": torch.cuda.get_rng_state_all()}, "save_reason": reason,
                   "checkpoint_generation": generation}
        # Two owned rolling slots bound disk usage. The currently committed slot is
        # untouched until the other slot has completed full readback and its receipt.
        final = out / f"resume_slot_{generation % 2}.pt"
        temp = final.with_suffix(".pt.partial")
        with open(temp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, final)
        digest = sha256_file(final)
        atomic_json(str(final) + ".receipt.json", {"schema": "epode-full-state-receipt-v1", "path": str(final),
                    "bytes": final.stat().st_size, "sha256": digest, "step": step,
                    "training_fingerprint": report["training_fingerprint"]})
        atomic_json(out / "LATEST.json", {"schema": "epode-state-pointer-v1", "path": str(final), "step": step,
                     "bytes": final.stat().st_size, "sha256": digest, "reason": reason, "training_fingerprint": report["training_fingerprint"]})
        last_saved = step
        checkpoint_generation = generation
        emit("checkpoint", step=step, path=str(final), reason=reason, bytes=final.stat().st_size)

    try:
        if not stop.reason and config.get("validate_at_start", True):
            emit("validation", step=step, **evaluate(model, shadow, val, c, native, torch, config["val_rows"]))
        while step < config["steps"]:
            if stop.reason:
                break
            factor = lr_multiplier(step, config["steps"], config["warmup"])
            for group, base in zip(groups, base_lrs):
                group["lr"] = base * factor
            mbs, valid, after_step_state = producer.get()
            total = torch.zeros((), device="cuda")
            with shadow.on(train=True):
                for mb in mbs:
                    x, y, mk = native.to_dev(mb, c)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, aux = model(x, y, mk)
                    scaled = loss * (x.numel() / valid)
                    (scaled + aux / len(mbs)).backward()
                    total += scaled.detach()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("gradient_clip", 1.0), error_if_nonfinite=True)
            if not torch.isfinite(total):
                raise FloatingPointError("Non-finite assistant CE; optimizer step was not applied")
            om.step()
            oa.step()
            backend.clear_head_cache()
            om.zero_grad(set_to_none=True)
            oa.zero_grad(set_to_none=True)
            with torch.no_grad():
                loads = torch.stack([m.load.clone() for m in moes]) if moes else None
                for m in moes:
                    m.bias.add_(config.get("router_bias_lr", 2e-5) * torch.sign(m.load.mean() - m.load))
                    m.bias.sub_(m.bias.mean())
                    m.load.zero_()
            step += 1
            consumed_state = after_step_state
            seen += config["micro"] * config["accum"] * c.seq
            supervised += valid
            if step % config.get("log_every", 10) == 0 or step == 1:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - last_log
                emit("train", step=step, assistant_nll=float(total), grad_norm=float(gn), lr=groups[0]["lr"],
                     tokens_per_second=seen / max(elapsed, 1e-9), assistant_tokens_per_second=supervised / max(elapsed, 1e-9),
                     consumed_epoch=consumed_state["epoch"] + consumed_state["pos"] / data.n,
                     router_cv=float((loads.std(1) / loads.mean(1).clamp(min=1e-12)).max()) if loads is not None else None,
                     peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
                last_log, seen, supervised = time.monotonic(), 0, 0
            if config.get("stop_file") and Path(config["stop_file"]).exists():
                stop.request("stop_file")
            if config.get("max_runtime_seconds") and time.monotonic() - started >= config["max_runtime_seconds"]:
                stop.request("time_slice_complete")
            if time.time() >= admission["expires_at_unix"]:
                stop.request("admission_expired")
            if not stop.reason and (step % config["val_every"] == 0 or step == config["steps"]):
                emit("validation", step=step, **evaluate(model, shadow, val, c, native, torch, config["val_rows"]))
            if step % config["save_every"] == 0 or step == config["steps"] or stop.reason:
                save(stop.reason or ("complete" if step == config["steps"] else "periodic"))
        if last_saved != step:
            save(stop.reason or "complete")
        complete = step >= config["steps"]
        atomic_json(out / "STATUS.json", {"artifact_lock_protocol": ARTIFACT_LOCK_PROTOCOL,
                     "stage": "COMPLETED" if complete else "PAUSED_CHECKPOINTED", "step": step,
                     "total_steps": config["steps"], "reason": stop.reason, "training_fingerprint": report["training_fingerprint"]})
        emit("complete" if complete else "paused", step=step, reason=stop.reason)
        return 0 if complete else 75
    finally:
        producer.close()
        log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    stop = _ENTRY_STOP or StopRequest()
    previous = (_ENTRY_HANDLERS or install_stop_handlers(stop)) if args.execute else {}
    try:
        config = json.loads(Path(args.config).read_text())
        validate_config(config)
        # Validate the small lease/config first. A signal during a later full
        # multi-GB SHA preflight can then be attributed to this exact attempt.
        admission = validate_gpu_admission(args.config, config) if args.execute else None
        if Path(config["out"]).resolve() in (Path(config["data"]).resolve(), Path(config["init"]).resolve().parent):
            raise ValueError("Output artifact directory must be separate from source assets")
        # The publisher uses this same lock through preflight and execution.
        with artifact_lock(config["out"]) if args.execute else contextlib.nullcontext():
            if args.execute and pre_gpu_yield(stop, config, admission):
                return 75
            report = preflight(config)
            if args.execute and pre_gpu_yield(stop, config, admission):
                return 75
            if args.report:
                atomic_json(args.report, report)
            if not args.execute:
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return 0
            return run(config, report, admission, args.config, args.resume, stop=stop)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
