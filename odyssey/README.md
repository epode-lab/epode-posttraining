# Odyssey 15B post-training

| Folder | Contents |
|---|---|
| [`posttrain/`](posttrain) | the main line: single-GPU training engine (trunk, expert slices or full parameters), SFT data from a local teacher, DPO, GRPO with verified rewards and a colocated vLLM sampler, long-context data and training, serving and the sampling farm. Results and every run: [`posttrain/README.md`](posttrain/README.md) |
| [`thinking/`](thinking) | reasoning ("thinking") fine-tuning: self-distilled data, SFT rows with think tokens, the trainer (routed experts frozen, one 96 GB GPU), rejection sampling, IFEval / maths / code evaluation of thinking checkpoints |
| [`rl/`](rl) | large-batch RL rows for the base model: verified on-policy sampling, original function-writing tasks, row builders, and merging what the RL rows taught back into the base (`tv_merge.py`) |

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
