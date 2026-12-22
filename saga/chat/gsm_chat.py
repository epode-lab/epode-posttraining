"""GSM8K in chat mode (2026-11-27): the benchmark harness scores GSM8K 8-shot in plain completion ("The answer is X"), a format
the chat training never uses; this measures the chat models the way they answer. The 1,319 test questions (lm-eval's cached
gsm8k main/test), zero-shot, user turn = the question, rendered with chat_format as trained, greedy, up to 1,024 tokens; the
answer is the last \\boxed{...} (else the last number) compared numerically with the gold. The completion-mode GSM8K stays the
non-regression metric; this is diagnostic. usage: gsm_chat.py NAME EXPORT_DIR [...]   (pairs)   -> GSM_CHAT name acc"""
import json, re, sys
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import chat_format as CF
from datasets import load_dataset
from vllm import LLM, SamplingParams
K = 'saga7b'; enc = CF.encoder(K)
ds = load_dataset('openai/gsm8k', 'main', split='test')
gold = [float(x['answer'].split('####')[-1].strip().replace(',', '')) for x in ds]
num = lambda s: float(s.replace(',', '').rstrip('.')) if s else None


def pred(t):
    b = t.rfind('\\boxed{')
    if b >= 0:
        j, d = b + 7, 1
        while j < len(t) and d: d += {'{': 1, '}': -1}.get(t[j], 0); j += 1
        m = re.findall(r'-?\d[\d,]*\.?\d*', t[b + 7:j - 1])
        if m: return m[-1]
    m = re.findall(r'-?\d[\d,]*\.?\d*', t)
    return m[-1] if m else None


args = sys.argv[1:]
for name, exp in zip(args[0::2], args[1::2]):
    llm = LLM(exp, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.4, attention_backend='TRITON_ATTN', seed=1, max_num_seqs=512)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=1024, stop_token_ids=[CF.END_ID[K], CF.EOT_ID[K]])
    outs = llm.generate([{'prompt_token_ids': CF.prompt_ids(K, [{'role': 'user', 'content': x['question']}], enc)} for x in ds], sp)
    ok = 0
    for o, g in zip(outs, gold):
        p = pred(tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True))
        try: ok += p is not None and abs(num(p) - g) < 1e-6
        except ValueError: pass
    print('GSM_CHAT', name, round(100 * ok / len(gold), 2), flush=True)
    del llm
    import gc, torch; gc.collect(); torch.cuda.empty_cache()
