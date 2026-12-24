"""The plain-PyTorch engine (engine/pt_reference.py) under the real trainers, on a tiny random Epode model on CPU:

  * step(): the weighted loss and its gradient equal autograd through the model; frozen groups get no gradient
  * keep_nll: the per-row sums are the reply log-probabilities that DPO needs (pt_dpo.row_nll)
  * pt_sft.train with this engine: the loss falls on a few memorised rows, the log and the delta are written
"""
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "odyssey", "posttrain")
sys.path[:0] = [os.path.join(P, "engine"), os.path.join(P, "compat", "epode_hf")]
import pt_dpo  # noqa: E402
import pt_sft  # noqa: E402
from modeling_epode import EpodeConfig, EpodeForCausalLM  # noqa: E402
from pt_engine import group_of  # noqa: E402
from pt_reference import ReferenceEngine  # noqa: E402


def tiny(seed=0):
    torch.manual_seed(seed)
    c = EpodeConfig(vocab_size=128, d=32, n_layer=4, n_head=2, n_kv=1, head_dim=16, n_dense=1, dense_ff=64, n_exp=4, moe_top_k=2, exp_ff=16,
                    shared_ff=16, seq=64, window=8, global_every=2)
    m = EpodeForCausalLM(c)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.normal_(0, 0.08) if p.dim() >= 2 else p.fill_(1.0)
        for n, b in m.named_buffers():
            if n.endswith("ffn.bias"): b.zero_()
    return m.train()


def batch():
    g = torch.Generator().manual_seed(1)
    x = torch.randint(10, 128, (3, 24), generator=g)
    w = (torch.rand(3, 23, generator=g) < 0.5).float(); w[:, :5] = 0
    return x, w


def test_step_matches_autograd_and_freezes_the_other_groups():
    m = tiny(); x, w = batch()
    eng = ReferenceEngine(m, train=("attn", "emb"))
    assert {group_of(n) for n, _ in eng.named} == {"attn", "emb"} and eng.n_train == sum(p.numel() for _, p in eng.named)
    loss, n = eng.step(x, w, denom=float(w.sum()))
    assert n == int((w != 0).sum())
    got = {name: p.grad.clone() for name, p in eng.named}

    ref = tiny()
    for p in ref.parameters(): p.requires_grad_(True)
    lg = ref(x).logits[:, :-1].float()
    nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(3, -1)
    want = (w * nll).sum() / w.sum(); want.backward()
    assert loss == pytest.approx(float(want.detach()), rel=1e-5)
    params = dict(ref.named_parameters())
    for name, g in got.items():
        assert torch.allclose(g, params[name].grad, atol=1e-6), name
    assert all(p.grad is None for name, p in m.named_parameters() if group_of(name) not in ("attn", "emb"))


def test_keep_nll_gives_the_reply_log_probabilities_for_dpo():
    m = tiny(); x, w = batch(); eng = ReferenceEngine(m)
    per_row = pt_dpo.row_nll(eng, x, w)
    with torch.no_grad():
        lg = m(x).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(3, -1)
    assert torch.allclose(per_row, (w * nll).sum(1), atol=1e-5)
    assert all(float(p.grad.abs().sum()) == 0 for _, p in eng.named)          # backward=False adds no gradient


def test_sft_trainer_runs_on_the_reference_engine(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(8):
        ids = rng.integers(10, 128, 20).tolist(); mask = [0] * 8 + [1] * 12
        rows.append(json.dumps({"ids": ids, "mask": mask}))
    (tmp_path / "train.jsonl").write_text("\n".join(rows) + "\n")
    m = tiny(); eng = ReferenceEngine(m, train=("attn", "norm", "shared", "dense", "emb", "router", "experts"))
    cfg = dict(train=str(tmp_path / "train.jsonl"), out=str(tmp_path / "out"), lr=3e-3, epochs=40, micro_tokens=4096, step_tokens=1,
               warmup_ratio=0.0, log_every=1, beta2=0.95)
    eng, res = pt_sft.train(cfg, m, eng=eng, log=lambda *a: None)
    log = [json.loads(line) for line in open(tmp_path / "out" / "log.jsonl")]
    steps = [r["loss"] for r in log if r["event"] == "step"]
    assert res["steps"] == len(steps) > 10 and steps[-1] < 0.5 * steps[0]
    assert set(eng.delta_state()) == {n for n, _ in m.named_parameters()}
