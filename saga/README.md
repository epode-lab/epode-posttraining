# Saga 7B post-training

| Folder | Contents |
|---|---|
| [`chat/`](chat) | Saga 7B Instruct: chat SFT data, preference pairs, prompt sets and their verification |
| [`chat_en/`](chat_en) | the English chat and tool-use model (documented in its README) |
| [`coder/`](coder) | the code variant: code tasks, large-scale code DPO and completion-format distillation |
| [`prune/`](prune) | progressive pruning: layer-wise removal budgets on held-out rows, expert importance, distillation data |
| [`dense2b/`](dense2b) | distilling the 7B MoE into a ~2B dense model: initialisation, distillation, teacher selection |

Results of every run: [docs/POSTTRAINING_RESULTS.md](https://github.com/epode-lab/epode/blob/main/docs/POSTTRAINING_RESULTS.md) in the main repository.

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
