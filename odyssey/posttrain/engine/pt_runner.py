#!/usr/bin/env python3
"""pt_runner.py: long-lived experiment process for Odyssey post-training on one GPU (H100 NVL).

The 30 GB base model is loaded once. Experiments are json files in /data/pt/queue, taken in name order:
  {"name": "s001_lr1e5", "kind": "sft" | "eval" | "dpo" | "mine" | "sample" | "longctx" | "lcpt" | "rl", ...pt_sft.py settings (train, dev, lr, groups, ...)...,
   "init_from": "/data/pt/runs/X/delta.pt" (optional start point), "eval_tasks": [...] (default: all of suite F1),
   "interp": [0.5, 0.7] (also evaluate base + a * (trained - base)), "save_delta": true}
Per experiment: the trained groups are reset to the base values -> training -> evaluation in the same process -> /data/pt/runs/NAME/
(run_config.json, log.jsonl, result.json, eval*.json, eval*.samples.jsonl, delta.pt = only the trained tensors). The config file moves to
/data/pt/done (or /data/pt/failed with the traceback). Touch /data/pt/queue/STOP to end the process after the current experiment.
Generation uses the evaluation port's fused greedy path; training uses PTEngine, which reads the weights directly.
"""
import faulthandler, glob, json, os, shutil, sys, time, traceback
faulthandler.enable()                                      # a crash inside a kernel prints the Python stack to stderr (runner.out)
os.environ.update(EPODE_MODEL_DIR="/opt/flag_eval/model_np2", EPODE_MOE_GROUPED="0", EPODE_MOE_TGROUPED="1", EPODE_FUSED_PREFILL="1", EPODE_FUSED_STEP="1", EPODE_MOE_FUSED="1",
                  EPODE_FAST_GEN="1", FAST_GEN_BS="128", EPODE_TGROUPED_CFG='{"BM": 128, "BNU": 64, "BND": 64, "BK": 64, "WU": 4, "WD": 4, "SU": 2, "SD": 2}',
                  HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_ALLOW_CODE_EVAL="1")
os.environ.setdefault("FT_COMPILE", "1"); os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
for k, v in dict(HF_HOME="/opt/hf_home", XDG_CACHE_HOME="/opt/cache", TMPDIR="/opt/tmp", TRANSFORMERS_CACHE="/opt/hf_home", HF_DATASETS_CACHE="/opt/posttrain_v1/hf_datasets",
                 TRITON_CACHE_DIR="/opt/cache/triton", TORCHINDUCTOR_CACHE_DIR="/opt/cache/inductor").items(): os.environ[k] = v
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = ["/opt/flag_eval", HERE, os.path.join(HERE, "..", "data"), "/opt/posttrain_v1/code", "/data/posttrain_b300_backup/code", "/opt/posttrain_v1/pylib"]
import numpy as np, torch
import torch._dynamo
torch._dynamo.config.recompile_limit = 64                 # the fused kernels see many shape regimes (short / windowed / long rows, 1 or many rows); at the default of 8
torch._dynamo.config.accumulated_recompile_limit = 2048   # _kv_bwd fell back to the slow uncompiled path in the middle of a run (12-22)
from flag_eval_build import build
from pt_engine import PTEngine, group_of
import pt_sft, pt_dpo, pt_mine
from pt_eval import OdyEval
from ody_chat import OdyRenderer, init_system

ROOT = "/data/pt"; BASE = os.environ.get("PT_BASE", "/opt/h200_run/merges/ramp_steep_37750.pt")
FULL = os.environ.get("PT_FULL") == "1"                    # a card that holds full-parameter training (about 180 GB of weights + optimizer state): experts can be trained
ALL = ("attn", "norm", "shared", "dense", "emb", "router") + (("experts",) if FULL else ())
for d in ("queue", "done", "failed", "runs", "logs"): os.makedirs(f"{ROOT}/{d}", exist_ok=True)
LOG = open(f"{ROOT}/logs/runner.log", "a")
def say(*a):
    LOG.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(x) for x in a) + "\n"); LOG.flush()

t0 = time.time(); m = build(BASE, "/opt/flag_eval/full_C.json"); m.eval()
R = OdyRenderer(); init_system(m, R)
eng_all = PTEngine(m, ALL)
calib = os.environ.get("PT_CALIB", "/opt/h200_run/rl/rows_r4/rows.u16")
rows = np.fromfile(calib, dtype=np.uint16, count=8 * 1024).astype(np.int64); x = torch.from_numpy(rows).view(8, 1024).cuda(); x[:, 0] = 0
eng_all.reorder_experts(x); del x
for _, p in eng_all.named: p.grad = None
base_state = eng_all.delta_state()                         # CPU copy of every group a job may train (PT_FULL: all 15.1B parameters, about 30 GB of host memory)
dirty = set()                                              # groups the previous job changed; only these are put back before the next job
ev = OdyEval()
try:
    import pt_lm_eval
    rb = pt_lm_eval.RealBench(limit=int(os.environ.get("PT_REALBENCH_LIMIT", "40")))
except Exception as e:
    rb = None; print("realbench not loaded:", repr(e)[:200])
say(f"runner ready in {time.time() - t0:.0f} s{' (PT_FULL: experts trainable)' if FULL else ''}: base {BASE}, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB, eval tasks {list(ev.tasks)}")


def free():
    for p in m.parameters(): p.grad = None
    torch.cuda.empty_cache()


expert_base = None                                         # base values of expert slices that the current weights have changed (restored before the next job)


def slice_backup(state):
    """Base values of the expert rows that `state` is about to overwrite, in the same "::slice" / "::idx" form."""
    pm = dict(m.named_parameters()); out = {}
    for n, t in state.items():
        if not n.endswith("::slice"): continue
        p = pm[n[:-7]]; i = next(k for k, b in enumerate(eng_all.moe) if any(getattr(b.ffn, nm) is p for nm in ("w13", "w2")))
        idx = state[n[:-7] + "::idx"].to(p.device); phys = idx if eng_all.perm[i] is None else torch.argsort(eng_all.perm[i])[idx]
        out[n] = p.data[phys].cpu().clone(); out[n[:-7] + "::idx"] = state[n[:-7] + "::idx"].clone()
    return out


def run(cfg):
    name = cfg["name"]; out = f"{ROOT}/runs/{name}"; os.makedirs(out, exist_ok=True); res = dict(name=name, kind=cfg["kind"]); t1 = time.time()
    global expert_base, dirty
    eng_all.load_delta({k: v for k, v in base_state.items() if group_of(k) in dirty or group_of(k) not in ("experts", "router")})    # the big groups only when the last job changed them
    if expert_base is not None: eng_all.load_delta(expert_base); expert_base = None      # an earlier job trained expert slices: put the base values back
    dirty = set(cfg.get("groups", "").split(",")) & {"experts", "router"}
    if cfg.get("init_from"):
        st0 = torch.load(cfg["init_from"], map_location="cpu")
        if any(k.endswith("::slice") for k in st0): expert_base = slice_backup(st0)
        dirty |= {group_of(k) for k in st0 if "::" not in k} & {"experts", "router"}
        need = dirty - set(ALL)
        if need: raise RuntimeError(f"{cfg['init_from']} holds trained {sorted(need)}: start the runner with PT_FULL=1 on a card that fits full-parameter training")
        eng_all.load_delta(st0); del st0
    if (set(cfg.get("groups", "").split(",")) & {"experts"}) and not FULL: raise RuntimeError("groups with 'experts' need PT_FULL=1 (about 180 GB); on this card use expert_k")
    eng = None
    if cfg["kind"] == "sft":
        free()
        for attempt in range(3):                              # out of memory: restore the start point and retry with smaller micro-batches
            if cfg.get("expert_k") or cfg.get("recompute"):   # busiest experts learn too, or large micro-batches: the engine that can recompute layers
                from pt_lc_engine import LCEngine
                eng = LCEngine(m, tuple(cfg.get("groups", pt_sft.DEFAULTS["groups"]).split(",")), loss_chunk=cfg.get("loss_chunk", 4096), recompute=cfg.get("recompute", "auto"),
                               expert_k=cfg.get("expert_k", 0)); eng.perm = eng_all.perm
                if eng.expert_k and expert_base is None: expert_base = {k: v for k, v in eng.delta_state().items() if "::" in k}
            else: eng = PTEngine(m, tuple(cfg.get("groups", pt_sft.DEFAULTS["groups"]).split(",")), loss_chunk=cfg.get("loss_chunk", 4096)); eng.perm = eng_all.perm
            try:
                eng, res["train"] = pt_sft.train({**cfg, "out": out}, m, eng); break
            except torch.OutOfMemoryError:
                cfg["micro_tokens"] = int(cfg.get("micro_tokens", pt_sft.DEFAULTS["micro_tokens"]) * 0.8); say("out of memory in", name, "-> retry with micro_tokens", cfg["micro_tokens"])
                del eng; free(); eng_all.load_delta({k: v for k, v in base_state.items() if group_of(k) in dirty or group_of(k) not in ("experts", "router")})
                if expert_base is not None: eng_all.load_delta(expert_base)
                if cfg.get("init_from"): eng_all.load_delta(torch.load(cfg["init_from"], map_location="cpu"))
                os.replace(f"{out}/log.jsonl", f"{out}/log.oom{attempt}.jsonl")
        else: raise RuntimeError("out of memory three times")
        if cfg.get("save_delta", True): torch.save(eng.delta_state(), f"{out}/delta.pt")
    if cfg["kind"] == "dpo":                                   # preference training from init_from (the reference policy)
        free(); eng = PTEngine(m, tuple(cfg.get("groups", pt_dpo.DEFAULTS["groups"]).split(",")), loss_chunk=cfg.get("loss_chunk", 4096)); eng.perm = eng_all.perm
        eng, res["train"] = pt_dpo.train({**cfg, "out": out}, m, eng, R)
        if cfg.get("save_delta", True): torch.save(eng.delta_state(), f"{out}/delta.pt")
    if cfg["kind"] == "sample":                                # K verified samples per problem from the vLLM port (candidate = base conversion + delta)
        import subprocess
        free(); S = f"{ROOT}/sampler"; d = f"{ROOT}/vllm_models/base37750"; res["sample"] = {}
        if cfg.get("init_from"):
            d = f"{ROOT}/vllm_models/{name}"
            subprocess.run(["/opt/vllm-venv/bin/python", f"{S}/convert_split.py", "cand", f"{ROOT}/vllm_models/base37750", cfg["init_from"], d], check=True)
        try:
            subprocess.run(["bash", f"{S}/serve.sh", "start", d, str(cfg.get("gpu_fraction", 0.62))], check=True)
            for i, p in enumerate(cfg["pools"]):
                o = f"{out}/samples_{i}_{os.path.basename(p['pool']).split('.')[0]}.jsonl"
                r = subprocess.run([sys.executable, f"{S}/pt_sample.py", p["pool"], o, str(p.get("k", 4)), str(p.get("n", 0)), str(p.get("temp", 0.8)), str(p.get("max_new", 640))], capture_output=True, text=True)
                line = [l for l in r.stdout.splitlines() if l.startswith("PT_SAMPLE ")]
                res["sample"][os.path.basename(o)] = json.loads(line[-1][10:]) if line else dict(error=(r.stderr or r.stdout)[-400:])
        finally:
            subprocess.run(["bash", f"{S}/serve.sh", "stop"])
            if cfg.get("init_from") and not cfg.get("keep_model"):
                import shutil as _sh; _sh.rmtree(d, ignore_errors=True)
        cfg.setdefault("eval", False)
    if cfg["kind"] == "rl":                                    # on-policy RL with verifiable rewards (GRPO or reward-filtered), sampling in this process
        import importlib, pt_lc_engine, pt_rl
        importlib.reload(pt_lc_engine); importlib.reload(pt_rl); free()
        if not hasattr(sys.modules[type(m).__module__], "_logn_scale") or "sample_temperature" not in open(sys.modules[type(m).__module__].__file__).read():
            raise RuntimeError("the loaded model code has no temperature sampling (apply longctx/patch_sample.py and restart the runner)")
        eng, res["train"] = pt_rl.train({**cfg, "out": out}, m, eng_all, R, ev, say)
        if cfg.get("save_delta", True): torch.save(eng.delta_state(), f"{out}/delta.pt")
        cfg.setdefault("eval", True)
    if cfg["kind"] == "lcpt":                                  # long-context continued training or a length probe; pt_lc is reloaded per job, so its code can change without a restart
        import importlib, pt_lc_engine, pt_lc
        importlib.reload(pt_lc_engine); importlib.reload(pt_lc); free()
        eng, res["train"] = pt_lc.train({**cfg, "out": out}, m, eng_all, say)
        if eng is not None and cfg.get("save_delta", True): torch.save(eng.delta_state(), f"{out}/delta.pt")
        for f_ in ("ckpt_delta.pt", "ckpt.json", "crash_step"):          # the run's own resume checkpoint is superseded by delta.pt
            if os.path.exists(f"{out}/{f_}"): os.remove(f"{out}/{f_}")
        cfg.setdefault("eval", False)
    if cfg["kind"] == "longctx" or cfg.get("longctx"):         # long-context benchmarks (RULER, needle grid, ...) on the current weights, in this process
        free(); lc = cfg if cfg["kind"] == "longctx" else cfg["longctx"]
        if f"{ROOT}/longctx/code" not in sys.path: sys.path.insert(0, f"{ROOT}/longctx/code")
        import lx_task
        keep = getattr(m.config, "global_logn_base", 0)
        if lc.get("logn") is not None: m.config.global_logn_base = int(lc["logn"])
        try: res["longctx"] = lx_task.run(m, lc, f"{out}/longctx", say)
        finally: m.config.global_logn_base = keep
        if cfg["kind"] == "longctx": cfg.setdefault("eval", False)
    if cfg["kind"] == "mine":                                  # on-policy answers of the current weights on a prompt pool, with flags
        free(); res["mine"] = pt_mine.mine(m, R, cfg, f"{out}/mined.jsonl"); cfg.setdefault("eval", False)
    free()
    if cfg.get("eval", True):
        res["eval"] = ev.run(m, f"{out}/eval.json", cfg.get("eval_tasks")); free()
        if rb is not None and cfg.get("realbench", True):            # grammar / code / maths minimal pairs: post-training must not damage the language model
            r, rec_ = rb.run(eng_all); res["eval"].update(r); json.dump(res["eval"], open(f"{out}/eval.json", "w"), indent=1)
            with open(f"{out}/realbench.items.jsonl", "w") as f_:
                for x in rec_: f_.write(json.dumps(x) + "\n")
            free()
        if eng is not None and cfg.get("interp"):
            trained = eng.delta_state()
            for a in cfg["interp"]:
                eng_all.load_delta({k: (base_state[k].float() + a * (v.float() - base_state[k].float())).to(v.dtype) for k, v in trained.items() if k in base_state})
                res[f"eval_a{a}"] = ev.run(m, f"{out}/eval_a{a}.json", cfg.get("eval_tasks")); free()
    res["seconds"] = round(time.time() - t1, 1); json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    return res


while True:
    if os.path.exists(f"{ROOT}/queue/STOP"):
        os.remove(f"{ROOT}/queue/STOP"); say("STOP file found: runner ends"); break
    q = sorted(glob.glob(f"{ROOT}/queue/*.json"))
    if not q:
        time.sleep(5); continue
    f = q[0]
    try:
        cfg = json.load(open(f)); say("start", cfg["name"]); open(f"{ROOT}/current", "w").write(f); res = run(cfg)
        e = res.get("eval", {}); say("done", cfg["name"], f"{res['seconds']} s", json.dumps({k: e[k] for k in ("ifeval_p", "ifbench_loose", "multi_if_en", "multi_if_zh", "gsm8k", "gsm_plus", "math500", "humaneval", "mbpp", "mmlu", "ceval", "logiqa", "bfcl", "bfcl_irrelevance", "realbench", "realbench_lang", "realbench_code", "realbench_math", "open_stop", "open_loop") if k in e}),
                                    json.dumps(res.get("train", {})), json.dumps(res.get("mine", {})), json.dumps(res.get("sample", {})), json.dumps(res.get("longctx", {})))
        shutil.move(f, f"{ROOT}/done/{os.path.basename(f)}")
    except Exception:
        say("FAILED", f, traceback.format_exc()[-1500:]); shutil.move(f, f"{ROOT}/failed/{os.path.basename(f)}"); free()
    finally:
        if os.path.exists(f"{ROOT}/current"): os.remove(f"{ROOT}/current")      # still there after a hard crash: the supervisor moves that request to failed/
