#!/usr/bin/env python3
"""ifeval_think.py OUT_JSON MODE (RTX PRO 6000, 2026-12-18; IFEval of the newest thinking checkpoint). IFEval (google/IFEval,
541 prompts, local copy /opt/hf_eval/ifeval_raw) through the Odyssey vLLM server on :8399, same prompt format as eval_think.py:
  think   = "<|eot|><|user|>\\nPROMPT<|assistant|>\\n<think>\\n" (EV_TAGS=text); the reply scored is the text after "</think>";
            a reply whose thinking never closes scores as an empty reply (strict: the user never sees an answer)
  nothink = "<|eot|><|user|>\\nPROMPT<|assistant|>\\n"; the whole reply is scored (baseline for checkpoints without thinking)
  chat    = exactly the 12-08 base-checkpoint protocol of /opt/flag_eval/ifeval_chat/ifeval_chat.py (step 19000 36.41, Saga 18.11):
            "<|eot|><|user|>\\nPROMPT<|assistant|>" (no newline), max 1,024 new tokens, stop at EOT / END / <|user|>, reply lstrip("\\n")
Greedy, max EV_MAXTOK (3072) new tokens, stop at END / EOT. Scored with the IFEval checker of lm-eval 0.4.13 (utils.process_results):
prompt- and instruction-level accuracy, strict and loose; also the share of replies cut at the limit and of thinking left unclosed."""
import json, os, sys, time, urllib.request, concurrent.futures as cf
os.environ.update(HF_HOME="/opt/hf_home", HF_HUB_OFFLINE="1")
from tokenizers import Tokenizer
from lm_eval.tasks.ifeval import utils as U
OUT, MODE = sys.argv[1], sys.argv[2]; MAXTOK = int(os.environ.get("EV_MAXTOK", "3072"))
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); enc = lambda s: tok.encode(s, add_special_tokens=False).ids
TEXT_TAGS = os.environ.get("EV_TAGS") == "text"; END_TAG = "</think>" if TEXT_TAGS else "<|/think|>"
if MODE == "chat": MAXTOK = 1024
def prompt_ids(u):
    if MODE == "chat": return [0, 4] + enc("\n" + u) + [5]
    p = [0, 4] + enc("\n" + u.strip()) + [5] + enc("\n")
    if MODE != "think": return p
    return p[:-len(enc("\n"))] + enc("\n<think>\n") if TEXT_TAGS else p + [7] + enc("\n")
ds = [json.loads(l) for l in open("/opt/hf_eval/ifeval_raw/ifeval_input_data.jsonl")]   # local copy of google/IFEval
prompts = [prompt_ids(d["prompt"]) for d in ds]; out = [None] * len(prompts); t0 = time.time()
def call(lo):
    body = dict(model="odyssey", prompt=prompts[lo:lo + 128], max_tokens=MAXTOK, temperature=0, seed=1234, stop_token_ids=[9, 0] + ([4] if MODE == "chat" else []), skip_special_tokens=False)
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8399/v1/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=7200))
    for c in r["choices"]: out[lo + c["index"]] = (c["text"], c["finish_reason"])
with cf.ThreadPoolExecutor(8) as ex: list(ex.map(call, range(0, len(prompts), 128)))
agg = {k: [] for k in ("prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc")}
items, cut, unclosed, ntok = [], 0, 0, 0
for d, (t, fin) in zip(ds, out):
    cut += fin != "stop"; ntok += len(enc(t))
    if MODE == "think":
        i = t.find(END_TAG)
        if i < 0: unclosed += 1; ans = ""
        else: ans = t[i + len(END_TAG):]
    else: ans = t.lstrip("\n") if MODE == "chat" else t
    ans = ans.replace("<|reserved_0|>", "").replace("<|eot|>", "").strip()
    s = U.process_results(d, [ans])
    for k in agg: v = s[k]; agg[k] += v if isinstance(v, list) else [v]
    items.append(dict(key=d["key"], ids=d["instruction_id_list"], prompt=d["prompt"], reply=t, answer=ans, finish=fin, strict=s["prompt_level_strict_acc"]))
R = {k: round(100 * sum(v) / len(v), 2) for k, v in agg.items()}
R.update(stop_rate=round(100 * sum(x["finish"] == "stop" for x in items) / len(items), 1), cut_pct=round(100 * cut / len(ds), 2), think_unclosed_pct=round(100 * unclosed / len(ds), 2), mean_tokens=round(ntok / len(ds)), seconds=round(time.time() - t0))
json.dump(dict(mode=MODE, scores=R, items=items), open(OUT, "w"), ensure_ascii=False, indent=1)
print("IFEVAL", MODE, json.dumps(R), flush=True)
