# Serving Odyssey 15B for sampling and RL

vLLM 0.35 with a small Odyssey port (`vllm_plugin/`), used to sample verified answers at scale and as the RL sampler. These are working
scripts from the post-training runs; paths point at the pods' work folders and are meant to be edited.

| File | What it does |
|---|---|
| `vllm_plugin/epode_vllm.py` | Odyssey for vLLM: fp32 residual stream and norms as in the evaluation model, paged attention, vLLM's fused MoE kernel. Routed experts load through vLLM's expert weight loader when the parameter is sharded, so tensor parallel and expert parallel both start |
| `vllm_plugin/epode_vllm_ext.py` | Worker extension for RL weight sync: `POST /collective_rpc {"method": "epode_load", "args": [path]}` copies a file of trained tensors into every worker |
| `vllm_plugin/epode_vllm_plugin.py`, `pyproject.toml` | Registers the model in every vLLM process (general plugin entry point) |
| `serve_replicas.sh` | One replica per GPU (data parallel), OpenAI-compatible, chat template with tool calling and the Hermes tool parser |
| `bench_serve.py` | Throughput on the RL workload: K sampled answers per maths prompt, sent as token ids, at several concurrency levels |
| `greedy_check.py` | Greedy answers of a deployment, to compare parallel layouts with one-GPU replicas |
| `bench_layouts.sh` | Runs both on one-GPU replicas, tensor parallel 2, and data-parallel attention with expert-parallel MoE |
| `sampling_farm.sh` | Keeps the replicas busy: 8 verified answers per problem over the RL pools, in restartable shards |
| `farm_select.py` | Turns the farm output into RL prompts with signal (1 to 6 of 8 correct), shortest-correct SFT rows and on-policy DPO pairs |

The colocated RL sampler itself is `engine/pt_vllm.py` (started by `engine/pt_rl.py` when a job has `"sampler": {"kind": "vllm", ...}`).

## Parallel layouts on 2 × A100 80 GB (NVLink)

Chat model s030, 512 maths prompts × 8 answers, temperature 1, up to 512 new tokens.

| Layout | Generated tokens / s | Answers / s | Greedy answers identical to one-GPU replicas |
|---|---|---|---|
| Two one-GPU replicas, 256 sequences each | 14,674 | 62 | — |
| Two one-GPU replicas, 1,024 sequences each | 20,499 | 88 | reference |
| Tensor parallel 2 (experts split along the intermediate dimension; attention and dense layers replicated by this port) | 11,404 | 49 | 45 / 64 |
| Data-parallel attention + expert-parallel MoE, 40 experts per GPU (`--data-parallel-size 2 --enable-expert-parallel --hf-overrides '{"num_experts": 80}'`) | 20,776 | 89 | 42 / 64 |

With 1.87B active parameters the model fits one GPU, and independent replicas are the fastest layout. Expert parallel matches them
while holding half of the experts per GPU, which leaves more memory for the KV cache and is the layout for GPUs that cannot hold the
whole model. Tensor parallel is about half as fast here. Answers that differ from the replicas' diverge late, from bf16 summation order.

## Colocated RL sampler on one B300

A vLLM server with 30 % of the GPU runs beside the trainer. After every optimizer step the 1.53B trained trunk parameters (2.85 GB) are
written to `/dev/shm` and loaded by the server (about 2 s), so sampling stays on-policy up to bf16 numerics.

| GRPO round, 8 answers per prompt | Prompts | Sampling | Tokens / s | Training | Weight sync | Round |
|---|---|---|---|---|---|---|
| In-process generator | 128 | 84 s | 3,500 | 4–10 s | — | ≈ 95 s |
| Colocated vLLM | 256 | 8.8 s | 53,000 | 6–10 s | 1.8 s | ≈ 17 s |

The first start on a B300 builds FlashInfer's Blackwell attention and fused-MoE kernels (about 12 minutes on a 14-core CPU allowance);
later starts take a few minutes, mostly kernel autotuning and CUDA graph capture.
