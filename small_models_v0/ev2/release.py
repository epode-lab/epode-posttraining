#!/usr/bin/env python3
"""Stage a post-trained Epode model for the Hugging Face Hub (private repo), verify it, and optionally upload.

  release.py stage  FAMILY RUN_DIR OUT_DIR   -> hard-links the weights, copies tokenizer / config / remote code from the run's
                                               hf export (+ the base repo's remote code), writes generation_config.json with
                                               both stop tokens and a chat_template that reproduces the evaluation format
  release.py verify FAMILY OUT_DIR           -> loads OUT_DIR with transformers (trust_remote_code), checks that
                                               apply_chat_template gives exactly the token ids the evaluation harness used,
                                               and that greedy generation stops on its own
  release.py upload OUT_DIR REPO             -> creates REPO as private (if missing) and uploads OUT_DIR
FAMILY: note | verse | canto | saga. The README.md is written separately (model card) before upload.
"""
import json, os, shutil, sys
from pathlib import Path

BASE = {"note": "/opt/epode_release/_base/Note-0.5B-Base", "verse": "/opt/epode_release/_base/Verse-1B-Base",
        "canto": "/opt/epode_release/_base/Canto-3.3B-Base", "saga": "/opt/epode_runs/init/saga_base_hf"}  # Saga 7B: Verse chat ids
# Native chat format (ev2 gen.py EpodeEngine.render):
#   [EOT] + for each message: <role header> + content + END + "\n", then the assistant header.
#   Note / Verse: header = <|user|> / <|assistant|> / <|system|> + "\n"; END = <|reserved_0|> (id 9), EOT = <|eot|> (id 0).
#   Canto: header = <|im_start|> + role + "\n"; END = <|im_end|> (100265); EOT = <|endoftext|> (100257).
TEMPLATE = {
    "small": ("{{ '<|eot|>' }}{% for m in messages %}{{ '<|' + m['role'] + '|>' + '\n' + m['content'] + '<|reserved_0|>' + '\n' }}"
              "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' + '\n' }}{% endif %}"),
    "canto": ("{{ '<|endoftext|>' }}{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}"
              "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"),
}
STOP = {"small": [0, 9], "canto": [100257, 100265]}


def fam(f):
    return "canto" if f == "canto" else "small"


def stage(family, run, out):
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for p in run.iterdir():
        if p.suffix == ".safetensors" or p.name == "model.safetensors.index.json":
            t = out / p.name
            if t.exists():
                t.unlink()
            os.link(p, t)  # hard link: no extra disk
        elif p.name in ("config.json", "tokenizer.json"):
            shutil.copy(p, out / p.name)
    for f in ("configuration_epode.py", "modeling_epode.py"):
        shutil.copy(Path(BASE[family]) / f, out / f)
    k = fam(family)
    tc = json.loads((run / "tokenizer_config.json").read_text())
    tc["chat_template"] = TEMPLATE[k]
    (out / "tokenizer_config.json").write_text(json.dumps(tc, indent=1, ensure_ascii=False))
    g = json.loads((run / "generation_config.json").read_text())
    g["eos_token_id"] = STOP[k]
    (out / "generation_config.json").write_text(json.dumps(g, indent=1))
    cfg = json.loads((out / "config.json").read_text())
    assert cfg.get("auto_map"), "config.json has no auto_map"
    # modeling_epode.generate reads config.eos_token_id (not generation_config): it must list END too, or a plain
    # model.generate() runs past the end-of-turn token (found 2026-11-28 on Saga; Note / Verse releases had eos 0 only)
    cfg["eos_token_id"] = STOP[k]
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print("STAGED", out, sorted(p.name for p in out.iterdir()))


def verify(family, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, "/opt/epode_ev2/code/ev2")
    out = Path(out); k = fam(family)
    tok = AutoTokenizer.from_pretrained(out)
    # reference ids: the evaluation harness's own renderer
    if k == "canto":
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base").encode_ordinary
        eot, end, hdr = 100257, 100265, (lambda r: [100264] + enc(r + "\n"))
    else:
        from tokenizers import Tokenizer
        payload = json.loads((out / "tokenizer.json").read_text()); payload["added_tokens"] = []
        t = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))
        enc = lambda s: t.encode(s, add_special_tokens=False).ids if s else []
        eot, end, hdr = 0, 9, (lambda r: [{"system": 6, "user": 4, "assistant": 5}[r]] + enc("\n"))
    nl = enc("\n")

    def ref(msgs):
        ids = [eot]
        for m in msgs:
            ids += hdr(m["role"]) + enc(m["content"]) + [end] + nl
        return ids + hdr("assistant")

    convs = []
    for task in ("mtc", "chat_open", "ifeval"):
        for i, l in enumerate(open(f"/opt/epode_ev2/requests/{task}.jsonl")):
            if i >= 40:
                break
            r = json.loads(l)
            if "messages" in r:
                convs.append(r["messages"])
            else:  # mtc: user turns only; fill assistant turns to test the multi-turn format
                m = []
                for u in r["user_turns"]:
                    m += [{"role": "user", "content": u}, {"role": "assistant", "content": "好的，明白。 OK."}]
                convs.append(m[:-1])
    convs.append([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hi!"}])
    bad = 0
    for c in convs:
        a = tok.apply_chat_template(c, add_generation_prompt=True, tokenize=True)
        a = a["input_ids"] if isinstance(a, dict) else a
        if list(a) != ref(c):
            bad += 1
    print("TEMPLATE_MATCH", len(convs) - bad, "/", len(convs))
    model = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda")
    gen = json.loads((out / "generation_config.json").read_text())
    for q in ("What is the capital of France? Answer in one sentence.", "用一句话介绍一下长城。"):
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt")
        ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")
        o = model.generate(ids, max_new_tokens=128, do_sample=False)
        new = o[0][ids.shape[1]:].tolist()
        first = next((i for i, x in enumerate(new) if x in gen["eos_token_id"]), None)
        stopped = first is not None and first == len(new) - 1 or (first is not None and set(new[first:]) <= set(gen["eos_token_id"]))
        if not stopped:
            bad += 1  # generation went on past the first stop token
        print("GEN", json.dumps(dict(q=q, stopped=stopped, ntok=len(new), text=tok.decode(new, skip_special_tokens=True)), ensure_ascii=False))
    if bad:
        sys.exit("template mismatch or generation did not stop at the first stop token")


def upload(out, repo):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
    info = api.model_info(repo)
    assert info.private, "refusing to upload: repo is not private"
    api.upload_folder(folder_path=out, repo_id=repo, repo_type="model", commit_message="Post-trained instruct release")
    print("UPLOADED", repo, [s.rfilename for s in api.model_info(repo).siblings])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stage":
        stage(*sys.argv[2:5])
    elif cmd == "verify":
        verify(*sys.argv[2:4])
    else:
        upload(*sys.argv[2:4])
