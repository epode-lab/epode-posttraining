# Saga 7B English chat

English chat and tool-use fine-tuning of Saga 7B Instruct (LoRA). Results: [`docs/POSTTRAINING_RESULTS.md`](https://github.com/epode-lab/epode/blob/main/docs/POSTTRAINING_RESULTS.md) §2.

| Part | Files |
|---|---|
| Data | `convert_public.py` (public tool-use and instruction sets), `build_chat_en.py`, `build_chat_en_v2.py`, `build_v3.py`, `build_v3c.py`, `gen_rag_mem_pro.py` (programmatic retrieval / memory tasks), `gen_selfdistill.py`, `resample_base.py`, `gen_deepseek.py` (API teacher; key read from a local file) |
| Checks | `if_check.py` (constraint checker), `qwen_tasks.py` (local judge for constraint extraction and fact checks), `sd_stage.py`, `sd_postfix.py` |
| Training | `lora_chat_en.py`, `lora_chat_en_ddp.py`, `lora_chat_v3.py`, `lora_chat_v3b.py`, `merge_lora.py`, `to_pt.py`, `flex_patch.py` |
| Preference experiments | `pref_prompts.py`, `pref_sample_score.py`, `pref_train.py` |
| Evaluation | `chat_eval_en.py`, `tool_eval_en.py`, `tools_common.py`, `rag_mem_eval.py`, `judge_ds.py`, `bench_flex.py`, `bench_train.py` |
| Decoding | `lang_lock.py`: suppresses CJK tokens for prompts without CJK text |
