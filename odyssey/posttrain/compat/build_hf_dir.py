#!/usr/bin/env python3
"""build_hf_dir.py SRC_DIR OUT_DIR: a directory that `transformers` loads directly:
    tok = AutoTokenizer.from_pretrained(OUT);  model = AutoModelForCausalLM.from_pretrained(OUT, trust_remote_code=True, torch_dtype=torch.bfloat16)
SRC_DIR is a conversion made by sampler/convert_split.py (safetensors shards + index; the weight files are hard-linked, not copied).
Adds: the shared Epode remote-code package (configuration_epode.py, modeling_epode.py from epode/release/epode_hf), config.json with auto_map for
AutoConfig and AutoModelForCausalLM, tokenizer.json + tokenizer_config.json with the Jinja chat template (compat/chat_template.jinja, tool calling
included), generation_config.json with the three stop ids (9 end of reply, 0 end of text, 4 start of a user turn)."""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
for f in os.listdir(SRC):
    if f.endswith(".safetensors") and not os.path.exists(f"{OUT}/{f}"): os.link(f"{SRC}/{f}", f"{OUT}/{f}")
shutil.copy(f"{SRC}/model.safetensors.index.json", OUT); shutil.copy(f"{SRC}/tokenizer.json", OUT)
for f in ("configuration_epode.py", "modeling_epode.py"): shutil.copy(f"{HERE}/epode_hf/{f}", OUT)
c = json.load(open(f"{SRC}/config.json")); c.pop("source_checkpoint", None)
c.update(auto_map={"AutoConfig": "configuration_epode.EpodeConfig", "AutoModelForCausalLM": "modeling_epode.EpodeForCausalLM"}, architectures=["EpodeForCausalLM"],
         torch_dtype="bfloat16", tie_word_embeddings=True, bos_token_id=0, eos_token_id=9, pad_token_id=0)
json.dump(c, open(f"{OUT}/config.json", "w"), indent=1)
json.dump(dict(tokenizer_class="PreTrainedTokenizerFast", bos_token="<|eot|>", eos_token="<|reserved_0|>", pad_token="<|eot|>", model_max_length=c.get("seq", 4096),
               clean_up_tokenization_spaces=False, chat_template=open(f"{HERE}/chat_template.jinja").read()), open(f"{OUT}/tokenizer_config.json", "w"), indent=1, ensure_ascii=False)
json.dump(dict(bos_token_id=0, eos_token_id=[9, 0, 4], pad_token_id=0, do_sample=False, max_new_tokens=1024), open(f"{OUT}/generation_config.json", "w"), indent=1)
print("HF directory ready:", OUT, sorted(os.listdir(OUT)))
