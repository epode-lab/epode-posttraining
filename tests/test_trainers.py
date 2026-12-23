"""CPU tests of what each trainer family must get right, on the trainers' own functions (no model weights, no GPU):

  SFT    the loss weight of a token sits at the position that predicts it; batches cover every row once; optimizer steps count
         supervised tokens
  DPO    chosen rows first, the mask on the reply tokens only; the one-pass weighted gradient equals the gradient of
         -log sigmoid(beta * delta) (sign and scale); every pair is used once per epoch
  RL     group-normalised advantages (GRPO): zero mean, unit spread, clipping, the negative scale, groups without signal skipped;
         rejection-sampled fine-tuning keeps the shortest distinct correct answers; weights line up with the reply tokens
  AdamW  the compact optimizer takes the same steps as torch.optim.AdamW (bias correction, decoupled weight decay, no decay on
         norms and vectors, clipping)
  Interpolation  base + alpha * (tuned - base) on the changed tensors, the rest copied
"""
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "odyssey", "posttrain", "engine"), os.path.join(ROOT, "odyssey", "posttrain", "data")]
import pt_dpo  # noqa: E402
import pt_rl  # noqa: E402
import pt_sft  # noqa: E402
from pt_opt import CompactAdamW  # noqa: E402


# ------------------------------------------------------------------ SFT
def test_sft_weight_is_at_the_position_that_predicts_the_token():
    ids = np.array([5, 6, 7, 8, 9], dtype=np.int64)
    mask = np.array([0, 0, 1, 1, 1], dtype=np.float32)               # reply = tokens 7, 8, 9
    x, w = pt_sft.to_tensors([(ids, mask), (ids[:3], mask[:3])], [0, 1], "cpu")
    assert x.shape == (2, 5) and w.shape == (2, 4)
    assert w[0].tolist() == [0, 1, 1, 1]                             # position 1 predicts token 7, ..., position 3 predicts token 9
    assert w[1].tolist() == [0, 1, 0, 0] and x[1].tolist() == [5, 6, 7, 0, 0]     # padding carries no weight


def test_sft_batches_cover_every_row_once_and_respect_the_budget():
    rng = np.random.default_rng(0)
    rows = [(np.arange(n, dtype=np.int64), np.ones(n, dtype=np.float32)) for n in rng.integers(3, 1500, 300)]
    batches = pt_sft.make_batches(rows, micro_tokens=4096, seed=1, epoch=0)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(rows)))
    for b in batches:
        padded = pt_sft.pad_len(max(len(rows[i][0]) for i in b)) * len(b)
        assert padded <= 4096 or len(b) == 1
    steps = pt_sft.group_steps(rows, batches, step_tokens=20000)
    assert all(sup == sum(int(rows[i][1][1:].sum()) for mb in s for i in mb) for s, sup in steps)
    assert all(sup >= 20000 for s, sup in steps[:-1])


def test_sft_padding_rule():
    assert pt_sft.pad_len(1000) == 1000 and pt_sft.pad_len(1025) == 1280 and pt_sft.pad_len(1280) == 1280


# ------------------------------------------------------------------ DPO
def test_dpo_layout_chosen_first_and_mask_on_the_reply():
    pairs = [(np.array([1, 2, 3]), np.array([10, 11, 9]), np.array([20, 21, 22, 23])),
             (np.array([4, 5]), np.array([12, 9]), np.array([24, 9]))]
    x, w = pt_dpo.tensors(pairs, [0, 1], "cpu")
    assert x.shape[0] == 4
    assert x[0, :6].tolist() == [1, 2, 3, 10, 11, 9] and x[2, :7].tolist() == [1, 2, 3, 20, 21, 22, 23]
    assert w[0].tolist()[:6] == [0, 0, 1, 1, 1, 0]                   # positions 2..4 predict the three chosen tokens
    assert w[2].tolist()[:6] == [0, 0, 1, 1, 1, 1]
    assert w[1].tolist()[:3] == [0, 1, 1] and float(w[1, 3:].sum()) == 0


@pytest.mark.parametrize("beta", [0.05, 0.1, 0.5])
def test_dpo_weighted_gradient_equals_the_loss_gradient(beta):
    """pt_dpo trains with weight +s on the chosen NLL and -s on the rejected NLL, s = beta * sigmoid(-beta * delta). That must be the
    gradient of -log sigmoid(beta * [(lp_c - ref_c) - (lp_r - ref_r)]) with lp = -NLL."""
    torch.manual_seed(0)
    nll_c, nll_r = (torch.rand(16) * 30).requires_grad_(), (torch.rand(16) * 30).requires_grad_()
    ref_c, ref_r = -torch.rand(16) * 30, -torch.rand(16) * 30
    delta = (-nll_c - ref_c) - (-nll_r - ref_r)
    (-torch.nn.functional.logsigmoid(beta * delta).sum()).backward()
    s = beta * torch.sigmoid(-beta * delta.detach())
    assert torch.allclose(nll_c.grad, s, atol=1e-6) and torch.allclose(nll_r.grad, -s, atol=1e-6)
    # descending the weighted NLL raises the chosen reply's log-probability and lowers the rejected one's
    assert (nll_c.grad > 0).all() and (nll_r.grad < 0).all()


def test_dpo_micro_batches_use_every_pair_once():
    rng = np.random.default_rng(1)
    pairs = [(np.zeros(int(a)), np.zeros(int(b)), np.zeros(int(c))) for a, b, c in rng.integers(5, 400, (200, 3))]
    mb = pt_dpo.micro_batches(pairs, micro_tokens=9000, seed=3, epoch=0)
    assert sorted(i for b in mb for i in b) == list(range(200))
    for b in mb:
        t = max(len(pairs[i][0]) + max(len(pairs[i][1]), len(pairs[i][2])) for i in b)
        assert t * 2 * len(b) <= 9000 or len(b) == 1


# ------------------------------------------------------------------ RL
def test_grpo_advantages():
    rw = [1, 0, 0, 0,   1, 1, 1, 1,   0, 0, 0, 0,   1, 1, 0, 0]            # k = 4: one right, all right, none right, half
    adv, used = pt_rl.advantages(rw, 4, "grpo", adv_clip=10.0, neg_scale=1.0, keep=2, texts=[""] * 16)
    assert used == 2                                                   # groups with no spread carry no signal
    assert adv[4:12] == [0.0] * 8
    for g in (0, 12):
        a = np.array(adv[g:g + 4])
        assert abs(a.mean()) < 1e-9 and abs(a.std() - 1) < 1e-9
    assert adv[0] == pytest.approx(3 ** 0.5) and adv[1] == pytest.approx(-1 / 3 ** 0.5)


def test_grpo_clip_and_negative_scale():
    rw = [1] + [0] * 15
    adv, _ = pt_rl.advantages(rw, 16, "grpo", adv_clip=2.0, neg_scale=0.5, keep=2, texts=[""] * 16)
    assert adv[0] == 2.0                                               # sqrt(15) = 3.87, clipped
    assert adv[1] == pytest.approx(-0.5 / 15 ** 0.5)                   # negative advantages scaled


def test_rft_keeps_the_shortest_distinct_correct_answers():
    texts = ["long correct answer", "ok", "ok", "wrong", "mid one", "x"]
    rw = [1, 1, 1, 0, 1, 0]
    adv, used = pt_rl.advantages(rw, 6, "rft", adv_clip=3.0, neg_scale=1.0, keep=2, texts=texts)
    assert used == 1 and adv == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]         # "ok" once (duplicate dropped), then "mid one"


def test_rl_weights_line_up_with_the_reply_tokens():
    seqs = [(np.array([1, 2, 3, 4, 5]), 2, 0.7), (np.array([6, 7, 8]), 1, -1.5)]
    x, w = pt_rl.tensors(seqs, [0, 1], "cpu")
    assert w[0].tolist()[:4] == pytest.approx([0, 0.7, 0.7, 0.7])      # tokens 3, 4, 5 are the reply
    assert w[1].tolist()[:2] == pytest.approx([-1.5, -1.5]) and float(w[1, 2:].abs().sum()) == 0
    assert sorted(i for b in pt_rl.batches(seqs, 8000) for i in b) == [0, 1]


# ------------------------------------------------------------------ optimizer
def test_compact_adamw_matches_torch_adamw():
    torch.manual_seed(0)

    def model():
        torch.manual_seed(0)
        m = torch.nn.Sequential()
        m.add_module("lin", torch.nn.Linear(8, 4))
        m.add_module("norm", torch.nn.LayerNorm(4))
        return m
    a, b = model(), model()
    opt_a = CompactAdamW(a, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1, moment_dtype=torch.float32)
    decay = [p for n, p in b.named_parameters() if n == "lin.weight"]
    rest = [p for n, p in b.named_parameters() if n != "lin.weight"]
    opt_b = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}], lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
    x, y = torch.randn(32, 8), torch.randn(32, 4)
    for step in range(20):
        for m in (a, b):
            ((m(x) - y) ** 2).mean().backward()
        gn = opt_a.step(clip=0.5)
        torch.nn.utils.clip_grad_norm_(b.parameters(), 0.5)
        opt_b.step()
        opt_b.zero_grad()
        assert gn is not None and gn > 0
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(p, q, atol=1e-5), n
    assert all(float(p.grad.abs().sum()) == 0 for p in a.parameters())      # gradient sums are zeroed after the step


# ------------------------------------------------------------------ weight interpolation
def test_interpolation(tmp_path):
    base = {"model": {"emb.base.weight": torch.zeros(10, 2), "w": torch.zeros(3), "same": torch.ones(2)}}
    tuned = {"model": {"emb.weight": torch.full((10, 2), 4.0), "w": torch.full((3,), 2.0), "same": torch.ones(2), "new": torch.ones(1)}}
    torch.save(base, tmp_path / "b.pt")
    torch.save(tuned, tmp_path / "t.pt")
    script = os.path.join(ROOT, "odyssey", "thinking", "interp.py")
    r = subprocess.run([sys.executable, script, str(tmp_path / "b.pt"), str(tmp_path / "t.pt"), "0.25", str(tmp_path / "o.pt")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = torch.load(tmp_path / "o.pt")["model"]
    assert torch.equal(out["w"], torch.full((3,), 0.5))                # 0 + 0.25 * (2 - 0)
    assert torch.equal(out["emb.weight"][:7], torch.full((7, 2), 1.0)) and torch.equal(out["emb.weight"][7:9], torch.full((2, 2), 4.0))
    assert torch.equal(out["same"], torch.ones(2)) and torch.equal(out["new"], torch.ones(1))      # unchanged and new tensors are copied
