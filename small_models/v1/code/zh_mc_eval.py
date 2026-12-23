"""zh_mc_eval.py MODEL_DIR OUT.json — C-Eval (val, 52 subjects) and CMMLU (test, 67 subjects), 5-shot likelihood.

Same prompt as lm-eval's ceval-valid / cmmlu tasks ("{question}\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\n答案：", choices " A".." D",
the first 5 dev items of the subject as shots, <|eot|> prefix), but the data are read as plain files (C-Eval through datasets,
CMMLU from the CSVs in its zip) so that no dataset-repository code is executed. Reports the subject-weighted (per question) accuracy.
"""
import csv, io, json, os, sys, zipfile
import torch
import torch.nn.functional as F


def fmt(q, a, b, c, d):
    return f"{q.strip()}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n答案："


def load_sets():
    from datasets import load_dataset, get_dataset_config_names
    from huggingface_hub import hf_hub_download
    sets = {}
    for cfg in get_dataset_config_names("ceval/ceval-exam"):
        dev = load_dataset("ceval/ceval-exam", cfg, split="dev"); val = load_dataset("ceval/ceval-exam", cfg, split="val")
        shots = [(fmt(r["question"], r["A"], r["B"], r["C"], r["D"]), r["answer"]) for r in list(dev)[:5]]
        sets[("ceval", cfg)] = (shots, [(fmt(r["question"], r["A"], r["B"], r["C"], r["D"]), r["answer"]) for r in val])
    z = zipfile.ZipFile(hf_hub_download("haonan-li/cmmlu", "cmmlu_v1_0_1.zip", repo_type="dataset"))
    names = z.namelist()
    for n in names:
        if n.startswith("test/") and n.endswith(".csv"):
            subj = os.path.basename(n)[:-4]
            dn = f"dev/{subj}.csv"
            rd = lambda p: list(csv.DictReader(io.TextIOWrapper(z.open(p), encoding="utf-8")))
            shots = [(fmt(r["Question"], r["A"], r["B"], r["C"], r["D"]), r["Answer"]) for r in rd(dn)[:5]]
            sets[("cmmlu", subj)] = (shots, [(fmt(r["Question"], r["A"], r["B"], r["C"], r["D"]), r["Answer"]) for r in rd(n)])
    return sets


@torch.no_grad()
def main(model_dir, out):
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    bos = 100257 if tok.token_to_id("<|im_start|>") == 100264 else 0
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    choice_ids = [enc(" " + c) for c in "ABCD"]
    assert all(len(c) == 1 for c in choice_ids), choice_ids
    choice_ids = [c[0] for c in choice_ids]
    res = {"ceval": [0, 0], "cmmlu": [0, 0]}
    for (bench, subj), (shots, items) in load_sets().items():
        prefix = "".join(f"{q} {a}\n\n" for q, a in shots)
        batch = [[bos] + enc(prefix + q) for q, _ in items]
        for s in range(0, len(batch), 16):
            seqs = batch[s:s + 16]; T = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), T), bos, dtype=torch.long); att = torch.zeros_like(ids)
            for i, x in enumerate(seqs):
                ids[i, T - len(x):] = torch.tensor(x); att[i, T - len(x):] = 1
            lg = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False, logits_to_keep=1).logits[:, -1].float()
            pred = lg[:, choice_ids].argmax(-1).tolist()
            for p, (_, a) in zip(pred, items[s:s + 16]):
                res[bench][0] += int("ABCD"[p] == a); res[bench][1] += 1
    out_d = {k: (round(100 * v[0] / v[1], 2) if v[1] else None) for k, v in res.items()}
    out_d.update(n={k: v[1] for k, v in res.items()}, model=model_dir)
    json.dump(out_d, open(out, "w"), indent=1); print(json.dumps(out_d))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
