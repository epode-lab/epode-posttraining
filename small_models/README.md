# Note 0.5B, Verse 1B, Canto 3.3B post-training

| Folder | Contents |
|---|---|
| [`v0/`](v0) | the pipeline that produced the Instruct models of the model cards: anti-repetition and instruction-following data, preference pairs (`data2/`), fixed-protocol generation and scoring (`ev2/`), packing and inspection tools (`tools/`) |
| [`v1/`](v1) | post-training v1 (December 2026): source preparation, filters, decontamination, mix building, local-teacher distillation, SFT and DPO trainers, self-sampled RFT, weight interpolation and its configurations; the chat renderer is [`v1/code/chat_render.py`](v1/code/chat_render.py) |

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
