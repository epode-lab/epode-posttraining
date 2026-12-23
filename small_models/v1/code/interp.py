"""interp.py BASE_DIR TUNED_DIR OUT_PREFIX ALPHA [ALPHA...] — weight interpolation between the base and a tuned model (WiSE-FT).

out = base + alpha * (tuned - base) for every tensor (alpha 1 = tuned, 0 = base), computed in fp32 and saved in the release
dtype layout. Chat special rows (ids 4, 5, 6, 9) are always taken from the tuned model: the base never trained them.
Writes OUT_PREFIX_aXX/ (a loadable HF folder with the tuned model's tokenizer / chat template / generation config).
"""
import json, os, shutil, sys
import torch
from safetensors.torch import load_file, save_file

SPECIAL = [4, 5, 6, 9]


def main(base, tuned, prefix, alphas):
    b = load_file(os.path.join(base, "model.safetensors")); t = load_file(os.path.join(tuned, "model.safetensors"))
    # tied models: the release file stores one copy (emb.weight); files saved by sft_train.py may carry head.weight too
    alias = {"head.weight": "emb.weight", "emb.weight": "head.weight"}
    for src, dst in ((b, t), (t, b)):
        for k in list(dst):
            if k not in src and alias.get(k) in src:
                src[k] = src[alias[k]]
    assert b.keys() == t.keys(), set(b) ^ set(t)
    for a in alphas:
        out = f"{prefix}_a{int(round(a * 100)):02d}"; os.makedirs(out, exist_ok=True)
        sd = {}
        for k in t:
            x = b[k].float() + a * (t[k].float() - b[k].float())
            if k in ("emb.weight", "head.weight"):
                sp = [100264, 100265] if x.shape[0] > 100000 else SPECIAL
                x[sp] = t[k].float()[sp]
            sd[k] = x.to(t[k].dtype)
        save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
        for f in os.listdir(tuned):
            if f != "model.safetensors" and os.path.isfile(os.path.join(tuned, f)):
                shutil.copy(os.path.join(tuned, f), out)
        json.dump(dict(base=base, tuned=tuned, alpha=a), open(os.path.join(out, "interp.json"), "w"))
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4:]])
