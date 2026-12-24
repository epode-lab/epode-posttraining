# Epode post-training

Post-training code and results for the Epode language models: chat (SFT), preference training (DPO), self-sampled rejection
fine-tuning (RFT), weight interpolation, reasoning ("thinking") fine-tuning and large-batch RL. The base models, data pipeline and
training stack are in [epode-lab/epode](https://github.com/epode-lab/epode); inference is in
[epode-lab/epode-inference](https://github.com/epode-lab/epode-inference). Weights are not public yet.

## Layout

| Folder | What it is |
|---|---|
| [`small_models/v1/`](small_models/v1/) | Post-training v1 for Note 0.5B, Verse 1B and Canto 3.3B (December 2026): source preparation, filters, decontamination, mix building, local-teacher distillation, SFT and DPO trainers, self-sampled RFT, weight interpolation, the full chat evaluation suite, and the run scripts of every round |
| [`odyssey/posttrain/`](odyssey/posttrain/) | Odyssey 15B post-training towards a long-context reasoning model (December 2026, in progress): single-GPU training engine (trunk, expert slices, full parameters on a 288 GB card, long rows with layer recomputation), SFT / DPO / long-context training / RL with verifiable rewards, fast evaluation suite incl. IFBench, Multi-IF, BFCL and long-context benchmarks, Jinja chat template with tool calling for `transformers`, long-document and function-calling data pipelines |
| [`odyssey/thinking/`](odyssey/thinking/) | Reasoning fine-tuning of Odyssey 15B: self-distilled thinking data, trainer (routed experts frozen, one 96 GB GPU), IFEval / maths / code evaluation of thinking checkpoints |
| [`odyssey/rl/`](odyssey/rl/) | Large-batch RL rows for Odyssey 15B: verified sampling, function-writing tasks, row builders, RL rounds and merging the RL model back into the base |
| [`small_models/v0/`](small_models/v0/) | The pipeline that produced the Note, Verse and Canto Instruct models of the model cards: data generation (behaviour, instruction following, distillation), selection, evaluation (`ev2/`) and release tools |
| [`saga/`](saga/) | Saga 7B post-training: Instruct chat, the English chat and tool-use model (`chat_en/`), the coder variant, pruning and the 2B dense distillation experiments |

## Chat format

The chat format is rendered at token-id level (`small_models/v1/code/chat_render.py`), the same as the Instruct models of the model cards.
Note, Verse, Saga and Odyssey:

```
<|eot|><|user|>\n{user}<|end|>\n<|assistant|>\n{reply}<|end|>\n
```

`<|end|>` is `<|reserved_0|>` (id 9). Canto (cl100k vocabulary) uses
`<|endoftext|><|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{reply}<|im_end|>\n`. Loss is computed on the reply and
its end token only; control strings typed inside a message are removed, so they never act as control tokens. The base models never saw the role
tokens or `<|end|>` in pretraining, so before training their embeddings are set to the mean of the matching English words
(`<|end|>` to the embedding of `<|eot|>`).

## Results

### Instruct models of the model cards (each model card's own harness)

| | IFEval | GSM8K (chat) | natural stop % | repetition % | MMLU (5-shot) |
|---|---:|---:|---:|---:|---:|
| Note 0.5B Instruct | 47.1 | 6.6 | 99.0 | 0.7 | 32.0 |
| Verse 1B Instruct | 49.0 | 25.5 | 98.3 | 0.3 | 39.5 |
| Canto 3.3B Instruct | 58.4 | 47.8 | 98.3 | 1.0 | 47.1 |
| Saga 7B Instruct | 69.1 | 69.6 | 99.0 | 1.0 | 54.9 |

### Post-training v1, round 1 (one night on one B300)

Measured with the v1 harness against the model-card models. GSM8K and MATH-500 are 0-shot chat with `math_verify`; IFEval is
prompt-level strict; stop and repetition rates come from 300 open prompts (200 English, 100 Chinese).

| Model | avg8 | MMLU | C-Eval | CMMLU | IFEval | GSM8K | MATH-500 | stop % | repetition % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Note Instruct (model card) | 59.18 | 32.15 | 26.89 | 29.26 | 46.95 | 8.19 | 5.6 | 100.0 | 0.67 |
| v1 Note (SFT + DPO) | 59.11 | 35.04 | 29.49 | 30.05 | 27.54 | 14.10 | 8.0 | 91.33 | 6.67 |
| Verse Instruct (model card) | 63.62 | 39.40 | 30.83 | 32.06 | 51.76 | 27.07 | 19.6 | 99.67 | 3.00 |
| v1 Verse (SFT + DPO) | 63.58 | 40.44 | 28.38 | 31.55 | 35.30 | 27.67 | 14.6 | 91.67 | 5.67 |
| Canto Instruct (model card) | 68.08 | 47.09 | 36.70 | 36.40 | 54.34 | 50.19 | 29.8 | 99.67 | 1.00 |
| v1 Canto | 68.01 | 47.14 | 36.63 | 36.39 | 55.08 | 49.58 | 30.0 | 100.0 | 1.33 |

No family beat the model-card model on every metric, so none replaced it.

### Post-training v1, round 2 (self-sampled RFT and weight interpolation, one H100)

Self-distillation that keeps only the model's own verified answers, then interpolation with the model-card model
(model card + 0.7 × (candidate − model card)):

- **Note 0.5B**, interpolation 0.7: avg8 59.30, IFEval 47.50 prompt / 59.95 instruction level (+1.1 / +1.3 over the model-card model),
  with knowledge benchmarks back within noise.
- **Verse 1B**, interpolation 0.7: avg8 63.76 (level), IFEval 50.83 / 62.35 (+2.0 / +1.4), MATH-500 19.4 (+1.2), natural stop
  99.33 % → 100 %, repetition 3.0 % → 2.33 %.
- **Canto 3.3B**: the model-card model stays; the candidates gained IFEval but lost a little on GSM8K, MATH and avg8.

### Odyssey 15B, chat post-training (in progress)

From the step-37,750 pretraining average, trunk trained (1.53B parameters), one H100 NVL for SFT and one B300 for RL; fast suite, greedy, zero-shot
(details and every run in [`odyssey/posttrain/`](odyssey/posttrain/)):

| | IFEval | Multi-IF en | GSM8K | MATH-500 | HumanEval | MMLU | C-Eval | LogiQA | stop % | loop % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 38.82 | 21.33 | 60.8 | 43.0 | 43.9 | 43.33 | 42.5 | 28.11 | 94.67 | 13.33 |
| SFT (teacher set + multiple-choice rows) | 52.5 | 30.22 | 60.4 | 45.0 | 48.78 | 50.83 | 48.33 | 35.94 | 98.67 | 2.33 |
| SFT + GRPO on instructions, code and maths (r003) | **60.44** | **33.33** | **64.4** | 44.2 | **50.0** | **51.83** | **50.33** | **36.71** | 96.67 | 2.67 |

Both chat models answer about half of the English open prompts in Chinese, a defect of the teacher-written SFT set (details and the
fix in [`odyssey/posttrain/`](odyssey/posttrain/)).

### Odyssey 15B, thinking fine-tuning

Base: an Odyssey 15B checkpoint average. Trained: attention, shared experts, dense layers and embeddings (1.53B parameters); routed
experts and routers frozen. 62 steps, learning rate 1e-5, 8.2M tokens of self-distilled reasoning plus 15 % plain chat. Plain-text
`<think>` / `</think>` tags (no new tokens). Zero-shot generative results, greedy:

| | base (plain chat) | thinking (r4) |
|---|---:|---:|
| GSM8K | 54.97 | 57.01 |
| MATH-500 | 40.80 | 44.60 |
| GSM-Plus (1,200) | 43.92 | 46.33 |
| MMLU (1,200, generative) | 41.00 | 45.75 |
| LogiQA-en | 32.10 | 33.49 |
| MBPP | 41.20 | 41.60 |
| HumanEval | 46.95 | 10.98 |

HumanEval is the open problem: the thinking model writes reasoning where a code completion is expected.

### Odyssey 15B, large-batch RL

- RL rows only help with large steps. At 32 rows per step GSM8K rose 1.5 and BoolQ fell 7. At 256 rows per step, one row in 16
  from RL, 100 steps: GSM8K 50.49 → 58.38, MBPP 39.2 → 43.6, and a matching control run without RL rows stayed flat.
- The RL model merges back into the base: 0.65 × base merge + 0.35 × RL model raised GSM8K 54.97 → 57.47 with the other metrics level.
- One answer format in the RL data locks the model into it (GSM-Plus strict 28.5 → 3.1); later rounds use five answer formats.

## Lessons

- Small models should answer briefly: long teacher answers hurt stopping and repetition.
- Supervised training on teacher answers that pass the IFEval checkers raises IFEval; preference training on the same kind of
  data does not.
- Chat-style code distillation lowered HumanEval by about 8 points on Saga 7B; plain code data does not.
- Self-distillation (keep only the model's own verified answers) steadily improves instruction following, stopping and maths, but
  adds almost no knowledge; interpolating with the model-card model keeps most of the gain and brings knowledge back.
- New special tokens with tied embeddings were hard to train (they never closed, or repeated themselves); plain-text tags made of
  trained tokens work.

## Tests

```bash
pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest
```

CPU only, about a minute, run in CI on Python 3.10 and 3.12. The same trainers also run in [Tiny Epode](https://github.com/epode-lab/epode/blob/main/tiny/README.md), which post-trains a tiny model with them on CPU in the integration CI:

| Test | What it checks |
|---|---|
| `tests/test_chat_render.py` | the chat renderer: token layout, loss mask, end token, control strings typed inside a message |
| `tests/test_trainers.py` | SFT (loss weights at the predicting position, batching, step token counts), DPO (layout, mask, the weighted gradient equals the gradient of the DPO loss), RL (GRPO advantages, clipping, negative scale, rejection-sampled selection, weight alignment), the compact AdamW against `torch.optim.AdamW`, weight interpolation |
| `tests/test_reference_engine.py` | `engine/pt_reference.py`, the training step in plain PyTorch with the interface of the GPU engine: loss and gradient against autograd, frozen groups, the per-row log-probabilities DPO uses, and `pt_sft.train` running on it |
| `tests/test_selftests.py` | runs the self-tests kept next to their code: `lcreason/code/test_code.py`, `reasoning/test_reasoning.py`, and `engine/test_tiny.py` (the engines on a tiny random Epode model: gradients against autograd, expert slices, the length-aware query factor, optimizer steps, delta round trips) |

Checks that need a GPU, model weights or the Odyssey tokenizer, run on the training machine:

| Script | Needs |
|---|---|
| `odyssey/posttrain/engine/test_vllm_sampler.py MODEL_DIR` | a GPU, vLLM and a model folder: the colocated RL sampler and weight push |
| `odyssey/posttrain/compat/test_hf_load.py DIR` | a model folder: loading with plain `transformers` |
| `odyssey/posttrain/compat/test_template.py`, `odyssey/posttrain/tools/tc_test_template.py` | the Odyssey tokenizer and training conversations: the Jinja template against the renderer |
| `odyssey/posttrain/longctx/longx_selftest.py` | the Odyssey tokenizer: long-context request building |
| `small_models/v1/code/compile_test.py MODEL_DIR TRAIN.jsonl` | a GPU: timing of `torch.compile` on the training path |

## Licence

Apache-2.0, see [LICENSE](LICENSE).
