# Changelog

## 0.2.0 (2026-12-24)

- Tests of what each trainer family must get right: SFT loss weights and batching, DPO layout and the gradient of its loss, GRPO
  and rejection-sampled advantages, the compact AdamW against `torch.optim.AdamW`, weight interpolation; the self-tests kept
  next to the code (long-context generators, reasoning pipeline, the engines on a tiny random model) run in CI.
- A root `pyproject.toml` (`pip install -e ".[dev]"`); the README lists which checks run on CPU and which need the training machine.
- CI through the shared workflow of `epode-lab/.github`; two duplicate helpers removed.

## 0.1.0

First release.
