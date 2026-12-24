# Changelog

## 0.3.0 (2026-12-25)

- `pt_sft.load_rows` caches a file only after it was parsed whole (a file that failed half-way used to be served from the cache
  with the rows read so far).
- SFT and DPO refuse a run that would make no optimizer step; SFT checks this before the engine and the optimizer are built.
- RL anchor rows: their loss is checked before the step and logged on its own. An empty anchor set, or one with no supervised
  token (which looped for ever), is an error.
- RL: `top_p < 1` needs the vLLM sampler (the in-process sampler does not apply it), and so does a sampler comparison
  (`check_sampling`).

Correctness (each with a test):

- **No optimizer step without a finished backward pass and a finite loss and gradient.**
  - `CompactAdamW.step` raises `NonFiniteGradient` before it changes anything (weights, moments, master copies, step count)
    when the gradient norm is NaN or infinite.
  - SFT, DPO, RL and long-context training check the loss before the step, not after it.
  - RL: three out-of-memory errors in one round raise instead of stepping on a missing gradient. The retry restores the anchor
    queue, so it trains on the same rows. The update is now `pt_rl.policy_update`, testable on its own.

- `engine/pt_reference.py`: `ReferenceEngine`, the training step of `PTEngine` written with plain PyTorch autograd, for any
  device. `pt_sft.train` and `pt_dpo.train` run on it unchanged. It drives the post-training stage of Tiny Epode on CPU, and its
  tests check it against autograd and under the SFT trainer.
- The integration CI of the five code repositories (Tiny Epode included) now runs for this repository too. On a tag, the source
  archive and `SHA256SUMS` are attached to the GitHub release.
- Packaging metadata in the same shape as the other repositories, with bounded dependencies.

## 0.2.0 (2026-12-24)

- Tests of what each trainer family must get right: SFT loss weights and batching, DPO layout and the gradient of its loss, GRPO
  and rejection-sampled advantages, the compact AdamW against `torch.optim.AdamW`, weight interpolation; the self-tests kept
  next to the code (long-context generators, reasoning pipeline, the engines on a tiny random model) run in CI.
- A root `pyproject.toml` (`pip install -e ".[dev]"`); the README lists which checks run on CPU and which need the training machine.
- CI through the shared workflow of `epode-lab/.github`; two duplicate helpers removed.

## 0.1.0

First release.
