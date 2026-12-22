# Odyssey 15B post-training (December 2026, in progress)

Post-training of Odyssey 15B (15.12B total / 1.87B active parameters) towards a long-context reasoning model, on single GPUs:
an H100 NVL (94 GB) for the first experiments and a B300 (288 GB) for full-parameter training. Every number below is from this
code; nothing here is a release yet. The base is the steep-ramp checkpoint average to step 37,750 of the pretraining run.

## Layout

| Folder | What it is |
|---|---|
| [`engine/`](engine/) | Training and evaluation engine: hand-written forward and backward pass (`fast_train4.py`), trainable parameter groups and expert slices (`pt_engine.py`), long rows with layer recomputation and a length-aware query factor (`pt_lc_engine.py`), AdamW with fp32 master weights and bf16 moments (`pt_opt.py`), SFT, DPO, long-context training, RL (`pt_sft.py`, `pt_dpo.py`, `pt_lc.py`, `pt_rl.py`), the long-lived job runner (`pt_runner.py`), the fast evaluation suite (`pt_eval.py`, `pt_if_ext.py`, `pt_tools_eval.py`, `pt_lm_eval.py`), and the correctness tests (`test_tiny.py`, `verify_pt.py`, `verify_full.py`) |
| [`data/`](data/) | Chat layout at token-id level (`ody_chat.py`, with function calling), builders of the SFT sets, multiple-choice rows, preference pairs, a re-scorer |
| [`compat/`](compat/) | Jinja chat template (tool calling included) that reproduces the training token ids, a builder of a directory that plain `transformers` loads with `AutoModelForCausalLM`, and the tests of both |
| [`longctx/`](longctx/) | Long-context benchmarks (RULER 13 tasks, needle grid, LongBench, LongBench v2, InfiniteBench, MRCR, NoLiMa) run inside the runner, and the patches that add the length-aware query factor and temperature sampling to the fast inference path |
| [`lcdata/`](lcdata/) | Long-document training data rebuilt from public sources: 13-gram decontamination index, ProLong-64K subsets, Project Gutenberg, FinePDFs-Edu, long instruction sets, held-out books |
| [`tools/`](tools/) | Function-calling data: download, conversion of five public sets into one format with strict JSON Schema validation, template test |
| [`lcreason/code/`](lcreason/code/) | Generators of long-context code-reasoning tasks whose answers come from executing the code (6 families, 8K to 128K tokens) or from static analysis of real repositories |
| [`reasoning/`](reasoning/) | Reasoning mode (`/think` switch, plain-text `<think>` tags): format, row builder from verified samples, two-mode answer extraction, reward and advantage utilities for GRPO |
| [`sampler/`](sampler/) | Problem pools, verified sampling through the vLLM port, reward-filtered rows |

## What is trained

| Setting | Trained parameters | Memory | Where |
|---|---|---|---|
| Trunk (attention, norms, shared experts, dense layers, embeddings); routed experts and routers frozen | 1.53B | fits 94 GB | H100 NVL |
| Trunk + the K busiest routed experts of every layer (`expert_k`; experts are load-sorted, so they form one slice per tensor) | 2.89B at K = 8 | fits 94 GB | H100 NVL |
| Full parameters | 15.12B | about 180 GB of weights, gradients, fp32 master and moments | B300 |

The engine was checked against the stock model's autograd: on a tiny random model of the same class every check passes on CPU and on
the GPU (full-parameter gradient cosine ≥ 0.99997 per group; expert slices equal the rows of the full gradient; recomputation equals
the stored tape; the query factor matches autograd through the inference code; saved and reloaded deltas reproduce the logits bit for
bit). On the real 15B model (B300, 2 × 1,024 tokens, all 15.12B parameters) the gradient cosine against autograd is 0.99851 overall,
0.992 to 0.999 per group (bf16).

## Throughput (one H100 NVL, trunk training, optimizer included)

| Row length | Step | Tokens / s | Peak memory | Path |
|---|---|---|---|---|
| ≤ 2K, packed micro-batches | — | 17,400 – 18,500 | ≈ 90 GB | stored tape |
| 4,096 | 0.26 s | 15,754 | 59 GB | stored tape |
| 16,384 | 1.01 s | 16,222 | 89 GB | stored tape |
| 32,768 | 3.0 s | 10,923 | 61 GB | layer recomputation |
| 65,536 | 7.15 s | 9,166 | 76 GB | layer recomputation |
| 131,072 | 21.7 s | 6,032 | 71 GB | recomputation, checkpoints in host memory |

## Results so far (fast suite, greedy, zero-shot, chat layout)

Screening numbers: about 500 items per task (standard error ≈ 2.2 points). Final candidates go through the full official suite.
MMLU and LogiQA use the letter extraction of 12-22 (last explicit "answer is X").

| Run | IFEval | IFBench | Multi-IF en / zh | GSM8K | GSM-Plus | MATH-500 | HumanEval | MBPP | MMLU | C-Eval | LogiQA | stop % | loop % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (step-37,750 average) | 38.82 | 18.33 | 21.33 / 20.89 | 60.8 | 43.0 | 43.0 | 43.9 | 43.6 | 43.33 | 42.5 | 28.11 | 94.67 | 13.33 |
| SFT, teacher set, 1 epoch (s020) | 52.13 | 22.67 | 26.44 / 25.78 | 60.8 | 41.33 | 45.6 | 50.61 | 43.8 | 34.08 | 39.33 | 25.04 | 95.0 | 5.67 |
| **SFT, teacher set + multiple-choice rows (s030)** | **52.5** | 20.67 | **30.22** / 24.44 | 60.4 | 43.83 | 45.0 | 48.78 | 45.6 | **50.83** | **48.33** | **35.94** | **98.67** | **2.33** |
| DPO on own failures, from a 300-step SFT (d001) | 50.46 | 23.0 | 27.78 / 24.22 | 63.4 | 42.83 | 42.6 | 49.39 | 45.8 | 39.67 | 43.83 | 27.19 | 99.33 | 2.0 |

- **Teacher answers beat the original dataset answers.** On the same 10 sources the teacher-written set gives MATH-500 45.0 against 41.8, HumanEval 49.4 against 47.0, and loop rate 5.7 % against 16.3 %.
- **Multiple-choice rows fixed a format problem, not lost knowledge.** After plain SFT about 30 % of MMLU replies reasoned first and never stated a letter (11 % for the base model). Accuracy among replies that did state a letter stayed at 48–49 %. Short answer-first multiple-choice rows (53,939, overlap-checked against the test sets, see `data/build_mc.py`) brought MMLU to 50.8. C-Eval and LogiQA went past the base model as well, although LogiQA itself is not in that data.
- **DPO on the model's own looping and constraint-breaking answers** (1,681 pairs, 46 steps) cut loops to 2 % and raised natural stops to 99.3 %.
- **Training the 8 busiest experts of every layer as well (x001), in plain SFT, gave nothing measurable** over trunk-only training with the same data, learning rate and steps. Dev loss was 1.193 against 1.197; IFEval 45.1 vs 46.0, GSM8K 62.0 vs 60.6, MATH-500 44.8 vs 44.8, HumanEval 46.3 vs 45.7. Whether full-parameter training helps is being tested on capability training (long context, RL) on the B300.

**Function calling (BFCL v3, 1,240 items, AST matching; tool data not trained yet)**

| | simple | multiple | parallel | parallel multiple | mean of the four | irrelevance | well-formed calls |
|---|---|---|---|---|---|---|---|
| base | 38.75 | 30.0 | 14.0 | 11.5 | 23.56 | 72.08 | 38.5 % |
| s030 | 28.75 | 25.5 | 9.0 | 12.5 | 18.94 | 90.0 | 30.5 % |

Without tool data, chat SFT makes the model call less (better at "irrelevance", worse at calling). The tool set in `tools/` (57,435
conversations, 44,063 validated calls, plus 7,919 When2Call preference pairs) is the next ingredient.

**Long context (RULER 13 tasks, 25 items per task and length; needle grid: 10 depths × English and Chinese)**

| | RULER 4K | 8K | 16K | 32K | needle 4K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|---|---|---|---|
| base | 66.02 | 40.58 | 20.21 | 11.46 | 100 | 62.5 | 35.0 | 20.0 | 10.0 |
| base + query factor at inference only | — | 39.75 | 21.84 | 11.56 | — | 65.0 | 40.0 | 20.0 | — |
| s030 (chat SFT) | 66.32 | 37.56 | 21.19 | 11.48 | 100 | 60.0 | 32.5 | 20.0 | — |
| 40-step 32K pilot (4.4M tokens, a pipeline check) | 65.64 | 42.21 | 23.7 | 11.78 | 100 | 60.0 | 37.5 | 20.0 | — |

The model was pretrained at 4,096 tokens: retrieval is perfect within that length and falls quickly beyond it; chat SFT neither helps
nor hurts. On held-out books the per-position loss stops improving after 4K (2.349 at 4–8K, 2.404 at 8–16K, 2.421 at 16–32K). The
query factor applied only at inference lowers it slightly (2.400, 2.408), and leaves positions below 4,096 exactly unchanged.

## Long-document training data (`lcdata/`)

| Source | Documents | Tokens | Mean length |
|---|---|---|---|
| Project Gutenberg, English (16 shards, without the shard used as benchmark haystack) | 18,200 | 1.78B | 97,744 |
| FinePDFs-Edu, Chinese (6 shards) | 69,333 | 1.26B | 18,185 |
| ProLong-64K, whole repositories | 14,005 | 1.06B | 75,599 |
| ProLong-64K, arXiv | 73,539 | 1.00B | 13,624 |
| ProLong-64K, books | 14,646 | 1.00B | 68,163 |
| FinePDFs-Edu, English (6 shards) | 74,647 | 0.96B | 12,826 |
| ProLong-64K, textbooks | 3,564 | 0.22B | 62,915 |
| ProLong-64K, OpenWebMath (8 shards) | 63,113 | 0.13B | 2,088 |
| **Total** | | **7.41B** | |

Every document went through a 13-gram index of short benchmarks (98,484 items) and long benchmarks (contexts, questions and answers of
LongBench, LongBench v2, MRCR, NoLiMa, InfiniteBench, RULER QA sources): 203M grams.

## Next

1. On the B300: speed and memory probes, then a like-for-like 32K long-context comparison of trunk-only and full-parameter training.
2. Long-context continued training (mixed 8K–128K rows, query factor on, chat replay), judged by RULER retention against 4K, the needle
   grid, LongBench / InfiniteBench and per-position loss, with RealBench and the short suite as guards.
3. RL with verifiable rewards (`engine/pt_rl.py`, in-process sampling) for maths and code; reasoning mode from verified self-samples.
4. Tool data, multi-turn and Chinese constraint data in the SFT mix; DPO for loops and for when to call a tool.
5. Re-run the recipe on the latest pretraining average and pass the full official suite with no metric regressing.
