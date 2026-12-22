#!/usr/bin/env python3
"""Base-capability retention suite (log-likelihood, base prompts, no chat template), protocol = regression_v1:
avg8 0-shot (HellaSwag/ARC-C/ARC-E/PIQA/OBQA/SciQ acc_norm; Winogrande/BoolQ acc) + MMLU 5-shot (+ optional CMMLU/C-Eval).
Epode models: native tokenizer with one real BOS (EOT id), exactly as regression_v1."""
import argparse, importlib.util, json, os, sys, time, types
from pathlib import Path

os.environ.setdefault("HF_HOME", "/opt/hf17")
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "/opt/epode_posttrain_upgrade_20261126/chat33/regression_v1")
sys.path.insert(0, "/opt/epode_posttrain_upgrade_20261126/chat33/regression_v1/vendor/antlr411")

AVG8 = {"hellaswag": "acc_norm,none", "arc_challenge": "acc_norm,none", "arc_easy": "acc_norm,none", "piqa": "acc_norm,none",
        "openbookqa": "acc_norm,none", "sciq": "acc_norm,none", "winogrande": "acc,none", "boolq": "acc,none"}
RUNTIME = {"note05b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py",
           "verse1b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py",
           "canto3b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py",
           "saga7b": "/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="hf")
    ap.add_argument("--batch", type=int, default=0, help="0 = 8 for canto3b (100k vocab logits), else 32")
    ap.add_argument("--suites", default="avg8,mmlu")
    a = ap.parse_args()
    import torch
    a.batch = a.batch or {"canto3b": 8, "saga7b": 16}.get(a.kind, 32)
    # shared GPU: cap this process's allocator so its cache cannot grow into other jobs' memory
    cap = float(os.environ.get("LL_MEM_GB", "60"))
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    out = Path("/opt/epode_ev2/results") / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "loglik.json").exists():
        print("already done"); return
    if a.kind in RUNTIME:
        rp = RUNTIME[a.kind]
        pkg = "epode_ll_" + a.kind
        m = types.ModuleType(pkg); m.__path__ = [str(Path(rp).parent)]; sys.modules[pkg] = m
        spec = importlib.util.spec_from_file_location(pkg + ".modeling_epode", rp)
        rt = importlib.util.module_from_spec(spec); sys.modules[spec.name] = rt; spec.loader.exec_module(rt)
        cfg = rt.EpodeConfig.from_pretrained(a.model, local_files_only=True)
        model, info = rt.EpodeForCausalLM.from_pretrained(a.model, config=cfg, local_files_only=True, torch_dtype=torch.float32,
                                                          output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), info
        for n, p in model.named_parameters():
            if p.ndim >= 2 and not n.endswith("ffn.router") and p.is_floating_point():
                p.data = p.data.to(torch.bfloat16)
        from native_tokenizer import build_tokenizer
        tok = build_tokenizer(a.kind, "/opt/keyframe-v12-20261106/" + ("tok17/bpe65536_r1.json" if a.kind == "saga7b" else "tok/bpe49152.json"))
        lm = HFLM(pretrained=model.cuda().eval(), tokenizer=tok, batch_size=a.batch, max_length=4096, add_bos_token=True, device="cuda")
    else:
        lm = HFLM(pretrained=a.model, dtype="bfloat16", batch_size=a.batch, max_length=4096, device="cuda")
    part = out / "loglik.partial.json"  # finished suites survive an OOM retry
    res = json.loads(part.read_text()) if part.exists() else {}
    t0 = time.time()
    suites = a.suites.split(",")
    if "avg8" in suites and "avg8" not in res:
        r = simple_evaluate(model=lm, tasks=list(AVG8), num_fewshot=0, random_seed=1234, numpy_random_seed=1234,
                            torch_random_seed=1234, fewshot_random_seed=1234, bootstrap_iters=0)
        for t, k in AVG8.items():
            res[t] = r["results"][t][k]
        res["avg8"] = sum(res[t] for t in AVG8) / 8
        part.write_text(json.dumps(res))
    if "mmlu" in suites and "mmlu_5shot" not in res:
        r = simple_evaluate(model=lm, tasks=["mmlu"], num_fewshot=5, random_seed=1234, numpy_random_seed=1234,
                            torch_random_seed=1234, fewshot_random_seed=1234, bootstrap_iters=0)
        res["mmlu_5shot"] = r["results"]["mmlu"]["acc,none"]
        part.write_text(json.dumps(res))
    for extra in ("cmmlu", "ceval-valid"):
        if extra in suites:
            r = simple_evaluate(model=lm, tasks=[extra], num_fewshot=5, random_seed=1234, numpy_random_seed=1234,
                                torch_random_seed=1234, fewshot_random_seed=1234, bootstrap_iters=0)
            res[extra + "_5shot"] = r["results"][extra]["acc,none"]
    res["seconds"] = time.time() - t0
    (out / "loglik.json").write_text(json.dumps(dict(model=a.model, kind=a.kind, protocol="ev2_loglik_v1(=regression_v1 shots)", scores=res), indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    import time as _t
    for _attempt in range(15):
        try:
            main(); break
        except Exception as _e:  # shared GPU: wait for memory instead of failing the job
            if "out of memory" not in str(_e).lower():
                raise
            print("OOM, retry in 60s", flush=True)
            import torch, gc; gc.collect(); torch.cuda.empty_cache(); _t.sleep(60)
