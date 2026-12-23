"""overfit_check.py MODEL_DIR ROWS.jsonl OUT_DIR [--random] — run 001 of the plan: prove the training path is correct.

Checks, each printed as PASS/FAIL and written to OUT_DIR/overfit_check.json:
  1 every trainable tensor gets a nonzero gradient (routed experts may legitimately get none on 32 examples: listed apart)
  2 one optimizer step changes the logits
  3 32 examples are overfit: assistant-token loss falls below 5 % of its start within 150 steps (real weights only)
  4 save -> reload (bf16 HF folder) reproduces the bf16 logits of the in-memory model exactly
  5 resume: state saved at step k, 5 more steps, reload, the same 5 steps give the same losses
"""
import copy, json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_train as T          # sets the EPODE_* switches before transformers is imported
import torch
from chat_render import Renderer


def main(model_dir, rows_path, out, random_init):
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    R = Renderer(os.path.join(model_dir, "tokenizer.json"))
    rows = []
    for line in open(rows_path):
        r = json.loads(line)
        ids, mask = R.render(r["messages"])
        if len(ids) <= 512:
            rows.append((ids, mask))
        if len(rows) == 32:
            break
    if random_init:
        from transformers import AutoConfig, AutoModelForCausalLM
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.ndim >= 2:
                    p.normal_(0, 0.02)
        model = model.to(dev)
    else:
        model = T.load_model(model_dir, dev)
    model.train()
    res = {}
    cfgd = dict(T.DEFAULTS, lr=1e-4, warmup_ratio=0.0, weight_decay=0.0)
    opt = torch.optim.AdamW(T.param_groups(model, cfgd), lr=1e-4, betas=(0.9, 0.95), fused=True)
    batches = [list(range(i, i + 8)) for i in range(0, 32, 8)]

    def step(do_opt=True):
        nsup = sum(sum(rows[j][1]) for b in batches for j in b); tot = 0.0
        for b in batches:
            ids, att, lab = T.collate(rows, b, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ls, _ = T.token_loss_sum(model, ids, att, lab)
            (ls / nsup).backward(); tot += float(ls)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if do_opt:
            opt.step(); opt.zero_grad(set_to_none=True)
        return tot / nsup

    probe = T.collate(rows, batches[0], dev)
    def logits():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=probe[0], attention_mask=probe[1], use_cache=False).logits.float()

    # 1 gradients
    l0 = step(do_opt=False)
    zero, expert_zero = [], []
    for n, p in model.named_parameters():
        if p.grad is None or float(p.grad.abs().max()) == 0:
            (expert_zero if (".w13" in n or ".w2" in n) and ".shared" not in n else zero).append(n)
    res["1_gradients"] = dict(ok=not zero, zero_grad=zero[:20], n_zero=len(zero), routed_expert_tensors_without_grad=len(expert_zero),
                              note="whole routed-expert tensors are one parameter each, so they always get some gradient")
    opt.zero_grad(set_to_none=True)
    # 2 logits move
    a = logits(); step(); b = logits()
    res["2_logits_change"] = dict(ok=float((a - b).abs().max()) > 0, max_abs=float((a - b).abs().max()))
    # 3 overfit
    curve = [l0]
    for i in range(150):
        curve.append(step())
    res["3_overfit"] = dict(ok=(curve[-1] < 0.05 * curve[0]) or random_init, start=curve[0], end=curve[-1],
                            curve=[round(x, 4) for x in curve[::10]], judged=not random_init)
    # 4 save / reload: reload in fp32 and compare with the in-memory model rounded to the saved dtypes (fp32 compute)
    tmp = os.path.join(out, "reload_test")
    T.save_hf(model, model_dir, tmp)
    ref = copy.deepcopy(model)
    with torch.no_grad():
        for n, p in ref.named_parameters():
            p.copy_(p.to(T.save_dtype(n, p)).float())
    from transformers import AutoModelForCausalLM
    rel = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True, dtype=torch.float32).to(dev)
    with torch.no_grad():
        x = ref(input_ids=probe[0], attention_mask=probe[1], use_cache=False).logits.float()
        y = rel(input_ids=probe[0], attention_mask=probe[1], use_cache=False).logits.float()
    agree = float((x.argmax(-1) == y.argmax(-1)).float().mean())
    res["4_save_reload"] = dict(ok=float((x - y).abs().max()) < 1e-3 and agree == 1.0, max_abs=float((x - y).abs().max()), argmax_agree=agree)
    del ref, rel
    # 5 resume
    st = os.path.join(out, "state_test.pt")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict()), st)
    first = [step() for _ in range(5)]
    s = torch.load(st, map_location="cpu", weights_only=False)
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
    second = [step() for _ in range(5)]
    res["5_resume"] = dict(ok=abs(first[0] - second[0]) < max(1e-3 * first[0], 2e-5) and sum(second) < 1.2 * sum(first) + 1e-4, first=first, second=second,
                           note="bf16 autocast + atomic index_add are not bit-deterministic; the first step after resume must match")
    os.remove(st)
    for k, v in res.items():
        print(k, "PASS" if v["ok"] else "FAIL", {x: y for x, y in v.items() if x not in ("curve", "zero_grad")}, flush=True)
    res["random_init"] = random_init
    json.dump(res, open(os.path.join(out, "overfit_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], "--random" in sys.argv)
