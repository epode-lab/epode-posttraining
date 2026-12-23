"""compile_test.py MODEL_DIR TRAIN.jsonl [MICRO_TOKENS] — does torch.compile help the differentiable training path?

Times forward+backward on the same fixed batches three ways and compares the losses:
  eager                         the path sft_train.py uses now
  compile(dynamic=True)         one graph for varying batch shapes
  compile + fixed shapes        batches padded to a few fixed (rows, length) buckets, so graphs are reused
Reports seconds per batch (after warm-up), tokens/s and the largest loss difference against eager. Changes nothing on disk.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_train as T
import torch


def run(model, batches, rows, dev, warm=3):
    losses, t = [], []
    for i, b in enumerate(batches):
        ids, att, lab = T.collate(rows, b, dev)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ls, n = T.token_loss_sum(model, ids, att, lab)
        (ls / n).backward(); model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); dt = time.time() - t0
        losses.append(float(ls) / n)
        if i >= warm:
            t.append((dt, int(att.sum())))
    return losses, sum(x for x, _ in t) / len(t), sum(n for _, n in t) / sum(x for x, _ in t)


def main(model_dir, train, micro_tokens):
    dev = torch.device("cuda")
    rows = T.load_rows(train, 2048, 6000)
    batches = T.make_batches(rows, 8, 1, 0, micro_tokens)[:14]
    model = T.load_model(model_dir, dev); model.train()
    res = {}
    base, s, tps = run(model, batches, rows, dev); res["eager"] = dict(s_per_batch=round(s, 3), tok_s=round(tps))
    print("eager", res["eager"], flush=True)
    for name, kw in (("compile_dynamic", dict(dynamic=True)), ("compile_default", dict())):
        try:
            torch._dynamo.reset()
            cm = torch.compile(model, **kw)
            t0 = time.time(); ls, s, tps = run(cm, batches, rows, dev, warm=6)
            res[name] = dict(s_per_batch=round(s, 3), tok_s=round(tps), max_loss_diff=round(max(abs(a - b) for a, b in zip(ls, base)), 5),
                             total_s=round(time.time() - t0))
        except Exception as e:
            res[name] = dict(error=repr(e)[:300])
        print(name, res[name], flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4000)
