"""CPU-only admission, native pack and deterministic sampler contracts.

This module deliberately imports neither torch nor the native model repository.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.machinery
import json
import os
import time
from pathlib import Path

import numpy as np

NATIVE = {
    "note05b": {"vocab_size": 49152, "eot_id": 0, "end_id": 9, "seq": 4096},
    "verse1b": {"vocab_size": 49152, "eot_id": 0, "end_id": 9, "seq": 4096},
    "canto3b": {"vocab_size": 100352, "eot_id": 100257, "end_id": 100265, "seq": 4096},
    "saga7b": {"vocab_size": 65536, "eot_id": 0, "end_id": 9, "seq": 4096},
}
TOKENIZER_65536_SHA256 = "053e1cfe0807f7fdf3d6327111d32f775b57778b445c5fd91acef06c604f3b9a"
TOKENIZER_49152_SHA256 = "7d5bb75d1020b8cdcb9593dcb18c781e1df1ae82960dc4f16aaeda1368a249a4"
CL100K_RANKS_SHA256 = "3494aad2103f500f737237788f1e4c5237da95faba58dec1c2327e5b20024443"


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def sha256_file(path, block=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def require_local(path):
    """No mmap/checkpoint writes on the known object-store mount."""
    p = Path(path).absolute()
    resolved = p.resolve()
    if str(resolved) == "/workspace" or str(resolved).startswith("/workspace/"):
        raise ValueError(f"Stage this asset on local storage before training: {p}")
    mounts = []
    try:
        for row in Path("/proc/mounts").read_text().splitlines():
            cols = row.split()
            if len(cols) >= 3:
                mp = cols[1].replace("\\040", " ")
                if str(resolved) == mp or str(resolved).startswith(mp.rstrip("/") + "/"):
                    mounts.append((len(mp), cols[2]))
        if mounts and max(mounts)[1].startswith("fuse"):
            raise ValueError(f"FUSE storage is not supported for live training assets: {p}")
    except FileNotFoundError:
        pass
    return p


def assert_model_kind(meta, kind):
    if meta.get("kind") != kind and kind not in meta.get("compatible_kinds", []):
        raise ValueError(f"Wrong model/tokenizer pack: {meta.get('kind')} for {kind}")
    for k, v in NATIVE[kind].items():
        if meta.get(k) != v:
            raise ValueError(f"Native contract mismatch {k}: {meta.get(k)!r} != {v!r}")
    identity = meta.get("tokenizer_identity")
    if not isinstance(identity, dict):
        raise ValueError("Missing exact tokenizer identity")
    if kind in ("note05b", "verse1b"):
        if identity.get("family") != "bpe49152" or identity.get("sha256") != TOKENIZER_49152_SHA256:
            raise ValueError("49152-vocabulary tokenizer token mapping is not the verified native mapping")
    elif kind == "saga7b":
        if identity.get("family") != "bpe65536_r1" or identity.get("sha256") != TOKENIZER_65536_SHA256:
            raise ValueError("Saga 65536-vocabulary tokenizer mapping is not the verified native mapping")
    elif identity.get("family") != "cl100k_base" or identity.get("ranks_sha256") != CL100K_RANKS_SHA256:
        raise ValueError("Canto tokenizer rank mapping differs from the verified native mapping")
    if identity.get("plain_content_no_control_tokens") is not True:
        raise ValueError("Plain content must not parse privileged control tokens")


def validate_config(config):
    if config.get("schema") != "epode-native-sft-run-v1":
        raise ValueError("Unsupported run schema")
    if config.get("kind") not in NATIVE:
        raise ValueError("Unsupported native kind")
    for key in ("run_id", "init", "data", "out", "repo_root"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"Missing {key}")
    for key in ("steps", "micro", "accum", "save_every", "val_every", "val_rows"):
        if not isinstance(config.get(key), int) or isinstance(config[key], bool) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lr", "emb_lr"):
        if not isinstance(config.get(key), (float, int)) or not 0 < config[key] <= 0.01:
            raise ValueError(f"Invalid {key}")
    if not isinstance(config.get("warmup"), int) or not 0 <= config["warmup"] < config["steps"]:
        raise ValueError("warmup must be less than total optimizer steps")
    if not config.get("init_sha256") or len(config["init_sha256"]) != 64:
        raise ValueError("init_sha256 must identify the actual staged checkpoint")
    if not isinstance(config.get("seed"), int):
        raise ValueError("Explicit integer seed required")
    if config.get("router_bias_lr", 0) < 0 or config.get("max_runtime_seconds", 0) < 0:
        raise ValueError("Negative router/runtime setting")
    return config


def validate_gpu_admission(config_path, config, now=None, admission_path=None):
    """Validate root controller's existing GPU admission BEFORE importing torch."""
    p = admission_path or os.environ.get("EPODE_GPU_ADMISSION_FILE")
    if not p:
        raise ValueError("EPODE_GPU_ADMISSION_FILE is required; GPU scheduling belongs to the controller")
    gate = json.loads(Path(p).read_text())
    if gate.get("schema") != "epode-gpu-admission-v1" or gate.get("admitted") is not True:
        raise ValueError("GPU admission was not granted")
    if gate.get("run_id") != config["run_id"] or gate.get("config_sha256") != sha256_file(config_path):
        raise ValueError("GPU admission does not match this exact run config")
    clock = time.time() if now is None else now
    if not isinstance(gate.get("expires_at_unix"), (int, float)) or gate["expires_at_unix"] <= clock:
        raise ValueError("GPU admission expired")
    uuid = gate.get("gpu_uuid", "")
    if not isinstance(uuid, str) or not uuid.startswith("GPU-"):
        raise ValueError("Admission must identify a physical GPU UUID")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != uuid:
        raise ValueError("CUDA_VISIBLE_DEVICES must equal the admitted GPU UUID")
    return gate


def verify_receipt_file(root, name, record):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Invalid manifest relative path")
    f = root / name
    if not f.is_file() or f.stat().st_size != record.get("bytes"):
        raise ValueError(f"Missing/truncated release file: {f}")
    if sha256_file(f) != record.get("sha256"):
        raise ValueError(f"SHA256 mismatch: {f}")
    return f


def audit_pack(pack_dir, kind, sample_rows=256, verify_full=True):
    p = Path(pack_dir)
    meta = json.loads((p / "meta.json").read_text())
    assert_model_kind(meta, kind)
    n, width = meta.get("rows"), meta["seq"] + 1
    if not isinstance(n, int) or n <= 0:
        raise ValueError("Empty or invalid pack")
    sizes = {"rows.bin": n * width * 4, "mask.bin": n * width}
    if (p / "turn.bin").exists():
        if meta.get("turn_dtype") != "uint16" or meta.get("turn_semantics") != "assistant_turn_index; 0=context":
            raise ValueError("turn.bin must be uint16 assistant-turn ordinals, never token-type codes")
        sizes["turn.bin"] = n * width * 2
    for name, size in sizes.items():
        if (p / name).stat().st_size != size:
            raise ValueError(f"Pack byte size mismatch: {name}")
    r = np.memmap(p / "rows.bin", np.uint32, "r", shape=(n, width))
    m = np.memmap(p / "mask.bin", np.uint8, "r", shape=(n, width))
    idx = np.unique(np.r_[0, n - 1, np.linspace(0, n - 1, min(sample_rows, n), dtype=np.int64)])
    ids, mask = np.asarray(r[idx]), np.asarray(m[idx])
    if np.any(ids >= meta["vocab_size"]) or np.any(mask > 1):
        raise ValueError("Invalid token IDs or nonbinary assistant mask")
    if np.any(mask[ids == meta["eot_id"]]):
        raise ValueError("Document EOT/padding must carry no assistant loss")
    if np.any(mask[:, 0]) or np.any(ids[:, 0] != meta["eot_id"]):
        raise ValueError("Whole-dialog packing must start rows at unsupervised EOT")
    if np.any(mask[:, 1:].sum(1) == 0):
        raise ValueError("Pack row has no assistant targets")
    eos = (ids == meta["end_id"]) & (mask == 1)
    if np.any(eos.sum(1) == 0):
        raise ValueError("Sample row lacks a supervised assistant end token")
    if kind in ("note05b", "verse1b", "saga7b") and np.any(mask[np.isin(ids, [4, 5, 6])]):
        raise ValueError("Role headers must be unsupervised")
    if kind == "canto3b" and np.any(mask[ids == 100264]):
        raise ValueError("Canto IM_START headers must be unsupervised")
    if "turn.bin" in sizes:
        turns = np.memmap(p / "turn.bin", np.uint16, "r", shape=(n, width))
        tags = np.asarray(turns[idx])
        if np.any(tags[mask == 0]) or np.any(tags[mask == 1] == 0):
            raise ValueError("Assistant turn tags must match assistant mask exactly")
    return {"meta": meta, "sampled_rows": len(idx), "sampled_loss_tokens": int(mask.sum()), "sampled_supervised_end_tokens": int(eos.sum())}


def preflight(config, local_required=True):
    validate_config(config)
    p = Path(config["data"])
    if local_required:
        for path in (config["init"], config["data"], config["out"]):
            require_local(path)
    out = Path(config["out"])
    if out.resolve() in (Path(config["data"]).resolve(), Path(config["init"]).resolve().parent):
        raise ValueError("Run output must be separate from data/checkpoints")
    ready_path = p.parent / "DATA_READY.json"
    ready = json.loads(ready_path.read_text())
    if ready.get("schema") != "epode-packed-release-v1" or ready.get("training_released") is not True:
        raise ValueError("Data is not released for training")
    if ready.get("kind") != config["kind"] and config["kind"] not in ready.get("compatible_kinds", []):
        raise ValueError("Released dataset kind mismatch")
    q = ready.get("quality", {})
    if (q.get("benchmark_decontamination_verified") is not True
            or q.get("source_group_split_verified") is not True
            or q.get("unresolved_flags") != 0):
        raise ValueError("Benchmark/group-split quality release is incomplete")
    files = ready.get("files", {})
    for pack in (p, Path(str(p) + "_val")):
        for name in ("meta.json", "rows.bin", "mask.bin"):
            rel = str((pack / name).relative_to(p.parent))
            if rel not in files:
                raise ValueError(f"Missing release receipt: {rel}")
            verify_receipt_file(p.parent, rel, files[rel])
        turn = pack / "turn.bin"
        if turn.exists():
            rel = str(turn.relative_to(p.parent))
            if rel not in files:
                raise ValueError("Unreceipted turn annotations")
            verify_receipt_file(p.parent, rel, files[rel])
    train = audit_pack(p, config["kind"])
    val = audit_pack(Path(str(p) + "_val"), config["kind"])
    if train["meta"]["tokenizer_identity"] != val["meta"]["tokenizer_identity"]:
        raise ValueError("Train/validation tokenizer differs")
    if ready.get("tokenizer_identity") != train["meta"]["tokenizer_identity"]:
        raise ValueError("Release tokenizer differs from packed metadata")
    if sha256_file(config["init"]) != config["init_sha256"]:
        raise ValueError("Initial checkpoint hash mismatch")
    core_keys = ("kind", "init_sha256", "steps", "micro", "accum", "lr", "emb_lr", "flat_lr", "router_lr_multiplier", "router_bias_lr", "warmup", "gradient_clip", "seed", "model_adapter")
    identity = {k: config.get(k) for k in core_keys}
    identity["data_release_sha256"] = sha256_file(ready_path)
    identity["native"] = NATIVE[config["kind"]]
    identity["numpy_version"] = np.__version__
    for code in (Path(__file__), Path(__file__).with_name("native_train_sft.py"), Path(config["repo_root"]) / "runs17/chat/train_chat.py"):
        identity[code.name] = sha256_file(code)
    search_paths = [config["repo_root"], "/opt/omni-tide-20261102/source/kfv3", "/opt/omni-tide-20261102/source/ace"]
    for name in ("keyframe_train_take5_v4", "keyframe_extreme_backend", "keyframe_extreme_bench", "video_model_perf", "video_model_rope", "kf13_opt"):
        spec = importlib.machinery.PathFinder.find_spec(name, search_paths)
        if spec is None or not spec.origin:
            raise ValueError(f"Missing native dependency: {name}")
        identity[name + ".py"] = sha256_file(spec.origin)
    if config["kind"] in ("note05b", "verse1b"):
        spec = importlib.machinery.PathFinder.find_spec("kf12_model", search_paths)
        if spec is None or not spec.origin:
            raise ValueError("Missing Model12 native dependency")
        identity["kf12_model.py"] = sha256_file(spec.origin)
        cfg = "kf12t_cfg.json" if config["kind"] == "note05b" else "kf14_A_cfg.json"
        identity[cfg] = sha256_file(Path(config["repo_root"]) / cfg)
        for name in ("native_adapter.py", "contracts.py"):
            identity["small_models/" + name] = sha256_file(Path(__file__).resolve().parents[1] / "small_models" / name)
    identity["performance_environment"] = {k: os.environ.get(k) for k in ("KF_ATTN", "KF_CE", "LC_FAST", "LC_FP8", "PYTORCH_CUDA_ALLOC_CONF")}
    report = {"schema": "epode-sft-preflight-v1", "passed": True, "training_fingerprint": canonical_hash(identity), "identity": identity, "train": train, "validation": val}
    return report


class EpochSampler:
    """Resume from the CONSUMED step cursor, never a producer's lookahead cursor."""
    def __init__(self, n, seed, state=None):
        self.n, self.seed = int(n), int(seed)
        self.rng = np.random.default_rng(seed)
        self.epoch, self.pos = 0, 0
        self.permutation = self.rng.permutation(self.n)
        if state is not None:
            if state["n"] != self.n or state["seed"] != self.seed:
                raise ValueError("Sampler state belongs to a different dataset/seed")
            self.epoch, self.pos = state["epoch"], state["pos"]
            self.permutation = np.asarray(state["permutation"], dtype=np.int64)
            if len(self.permutation) != self.n or not 0 <= self.pos <= self.n:
                raise ValueError("Corrupt sampler cursor")
            self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])

    def take(self, count):
        out = []
        while len(out) < count:
            if self.pos == self.n:
                self.permutation = self.rng.permutation(self.n)
                self.pos, self.epoch = 0, self.epoch + 1
            take = min(count - len(out), self.n - self.pos)
            out.extend(self.permutation[self.pos:self.pos + take].tolist())
            self.pos += take
        return np.asarray(out, np.int64)

    def state_dict(self):
        return {"n": self.n, "seed": self.seed, "epoch": self.epoch, "pos": self.pos,
                "permutation": self.permutation, "rng_state": copy.deepcopy(self.rng.bit_generator.state)}


def lr_multiplier(step, total, warmup):
    """Linear warmup then decay; step is zero-indexed optimizer-step index."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))
