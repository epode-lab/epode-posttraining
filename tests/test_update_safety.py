"""An optimizer step happens only after a finished backward pass with a finite loss and a finite gradient (CPU, no weights):

  * CompactAdamW refuses a NaN or infinite gradient norm before it changes anything (weights, moments, master copies, step count)
  * pt_rl.policy_update: out of memory three times raises without a step; one out-of-memory error is retried and consumes the same
    anchor rows as a run without it; a NaN loss raises without a step
  * pt_sft.train: a NaN loss stops the run with the weights as they were
"""
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "odyssey", "posttrain", "engine"), os.path.join(ROOT, "odyssey", "posttrain", "data")]
import pt_rl  # noqa: E402
import pt_sft  # noqa: E402
from pt_opt import CompactAdamW, NonFiniteGradient  # noqa: E402


def _lin():
    torch.manual_seed(0)
    m = torch.nn.Sequential()
    m.add_module("lin", torch.nn.Linear(4, 3))
    return m


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_optimizer_refuses_a_non_finite_gradient_and_changes_nothing(bad):
    m = _lin()
    opt = CompactAdamW(m, lr=1e-2, moment_dtype=torch.float32)
    (m(torch.randn(8, 4)) ** 2).mean().backward()
    opt.step(clip=1.0)                                             # one good step, so the state is not all zeros
    before = ([p.detach().clone() for p in m.parameters()], [x.clone() for x in opt.m], [x.clone() for x in opt.v], opt.t)
    (m(torch.randn(8, 4)) ** 2).mean().backward()
    next(m.parameters()).grad[0, 0] = bad
    for clip in (1.0, None):
        with pytest.raises(NonFiniteGradient):
            opt.step(clip=clip)
    assert all(torch.equal(a, b) for a, b in zip(before[0], m.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(before[1], opt.m)) and all(torch.equal(a, b) for a, b in zip(before[2], opt.v))
    assert opt.t == before[3]


class FakeEng:
    """eng.step raises out-of-memory on the first `oom` calls, then returns `loss` for each micro-batch."""

    def __init__(self, oom, loss=1.0):
        self.oom, self.loss, self.calls, self.zeroed, self.recompute = oom, loss, 0, 0, False

    def step(self, x, w, denom=None):
        self.calls += 1
        if self.oom:
            self.oom -= 1
            raise torch.OutOfMemoryError("out of memory (simulated)")
        return self.loss, int((w != 0).sum())

    def zero_grads(self):
        self.zeroed += 1


class FakeOpt:
    def __init__(self):
        self.steps = 0

    def step(self, lr=None, clip=None):
        self.steps += 1
        return 0.5


def _round(eng, anchor=False):
    seqs = [(np.arange(12, dtype=np.int64), 4, 0.5), (np.arange(9, dtype=np.int64), 3, -0.5)]
    cfg = dict(micro_tokens=4096, clip=1.0, seed=0, anchor=None)
    arows = None
    if anchor:
        arows = [(np.arange(20, dtype=np.int64), np.r_[np.zeros(5), np.ones(15)].astype(np.float32)) for _ in range(6)]
        cfg["anchor"] = dict(tokens=10, alpha=1.0)
    events = []
    opt = FakeOpt()
    out = pt_rl.policy_update(cfg, eng, opt, seqs, used=2, lr=1e-6, rd=1, rec=lambda **k: events.append(k), dev="cpu", arows=arows, aq=[])
    return out, opt, events


def test_out_of_memory_three_times_raises_without_a_step():
    events, opt = [], FakeOpt()
    seqs = [(np.arange(12, dtype=np.int64), 4, 0.5)]
    with pytest.raises(RuntimeError, match="no update was made"):
        pt_rl.policy_update(dict(micro_tokens=4096, clip=1.0, seed=0, anchor=None), FakeEng(oom=3), opt, seqs, used=1, lr=1e-6, rd=1,
                            rec=lambda **k: events.append(k), dev="cpu")
    assert opt.steps == 0
    assert [e["event"] for e in events] == ["oom_retry", "oom_retry", "oom_retry", "oom"]


def test_one_out_of_memory_error_is_retried_on_the_same_rows():
    (loss1, _, aq1), opt1, ev1 = _round(FakeEng(oom=0), anchor=True)
    (loss2, _, aq2), opt2, ev2 = _round(FakeEng(oom=1), anchor=True)
    assert opt1.steps == opt2.steps == 1 and loss1 == loss2
    assert [sorted(b) for b in aq1] == [sorted(b) for b in aq2]            # the failed attempt did not use up anchor rows
    assert [e["event"] for e in ev2] == ["oom_retry", "anchor"]          # the anchor loss is logged on its own


def test_a_nan_loss_raises_without_a_step():
    with pytest.raises(RuntimeError, match="not finite"):
        _round(FakeEng(oom=0, loss=float("nan")))


def test_sft_stops_on_a_nan_loss_with_the_weights_unchanged(tmp_path):
    pytest.importorskip("transformers")
    sys.path.insert(0, os.path.join(ROOT, "odyssey", "posttrain", "compat", "epode_hf"))
    from modeling_epode import EpodeConfig, EpodeForCausalLM
    from pt_reference import ReferenceEngine
    torch.manual_seed(0)
    m = EpodeForCausalLM(EpodeConfig(vocab_size=64, d=32, n_layer=2, n_head=2, n_kv=1, head_dim=16, n_dense=1, dense_ff=64, n_exp=4, moe_top_k=2,
                                     exp_ff=16, shared_ff=16, seq=64, window=8, global_every=2))
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.normal_(0, 0.08) if p.dim() >= 2 else p.fill_(1.0)
        for n, b in m.named_buffers():
            if n.endswith("ffn.bias"):
                b.zero_()
    (tmp_path / "t.jsonl").write_text(json.dumps({"ids": list(range(10, 30)), "mask": [0] * 5 + [1] * 15}) + "\n")
    eng = ReferenceEngine(m)
    real = eng.step
    eng.step = lambda x, w, denom=None, backward=True: (float("nan"), real(x, w, denom, backward)[1])
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    with pytest.raises(RuntimeError, match="no update was made"):
        pt_sft.train(dict(train=str(tmp_path / "t.jsonl"), out=str(tmp_path / "o"), micro_tokens=4096, step_tokens=1, epochs=1), m, eng=eng)
    assert all(torch.equal(before[n], p) for n, p in m.named_parameters())


def test_a_file_that_fails_half_way_is_not_cached(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps({"ids": [1, 2, 3], "mask": [0, 1, 1]}) + "\n{broken\n")
    for _ in range(2):                                               # the second read must fail too, not return the first row
        with pytest.raises(json.JSONDecodeError):
            pt_sft.load_rows(str(p), 2048)


def test_sft_and_dpo_refuse_a_run_without_a_single_step(tmp_path):
    import pt_dpo
    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps({"ids": list(range(10, 20)), "mask": [0] * 5 + [1] * 5}) + "\n")
    with pytest.raises(ValueError, match="no optimizer step"):
        pt_sft.train(dict(train=str(p), out=str(tmp_path / "o"), step_tokens=1000), _lin(), eng=FakeEng(oom=0))
    assert pt_sft.group_steps(pt_sft.load_rows(str(p), 2048), [[0]], 1000) == []        # the plan that used to end silently


class AnchorEng(FakeEng):
    """The policy rows give a finite loss, the anchor rows (called with a larger denominator here) a NaN."""

    def step(self, x, w, denom=None):
        self.calls += 1
        return (float("nan") if denom and denom > 100 else 1.0), int((w != 0).sum())


def _anchor_round(eng, arows, tokens=10):
    seqs = [(np.arange(12, dtype=np.int64), 4, 0.5)]
    cfg = dict(micro_tokens=4096, clip=1.0, seed=0, anchor=dict(tokens=tokens, alpha=0.01))
    opt, events = FakeOpt(), []
    try:
        return pt_rl.policy_update(cfg, eng, opt, seqs, used=1, lr=1e-6, rd=1, rec=lambda **k: events.append(k), dev="cpu", arows=arows, aq=[])
    finally:
        _anchor_round.steps, _anchor_round.events = opt.steps, events


def test_a_nan_anchor_loss_raises_without_a_step():
    arows = [(np.arange(20, dtype=np.int64), np.r_[np.zeros(5), np.ones(15)].astype(np.float32))]
    with pytest.raises(RuntimeError, match="not finite"):
        _anchor_round(AnchorEng(oom=0), arows)
    assert _anchor_round.steps == 0 and _anchor_round.events[-1]["event"] == "nan"


def test_anchor_rows_that_cannot_supervise_anything_are_refused():
    with pytest.raises(ValueError, match="no rows"):
        _anchor_round(FakeEng(oom=0), [])
    unsupervised = [(np.arange(20, dtype=np.int64), np.zeros(20, dtype=np.float32))]
    with pytest.raises(ValueError, match="no supervised tokens"):                  # this used to loop for ever
        _anchor_round(FakeEng(oom=0), unsupervised)


def test_top_p_below_one_needs_the_sampler_that_applies_it():
    pt_rl.check_sampling(dict(top_p=1.0))
    pt_rl.check_sampling(dict(top_p=0.9, sampler="vllm"))
    with pytest.raises(ValueError, match="does not apply top_p"):
        pt_rl.check_sampling(dict(top_p=0.9))
    with pytest.raises(ValueError, match="compare"):
        pt_rl.check_sampling(dict(top_p=0.9, sampler="vllm", sampler_compare=8))
