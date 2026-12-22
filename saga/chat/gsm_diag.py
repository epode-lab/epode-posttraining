"""Why does chat-mode GSM8K drop (F3 70.9 -> v3m+ 66.0)? 200 test questions, greedy, both models: accuracy, finish reasons
(cut at 1,024 tokens?), output length, answer found or not, and a few wrong answers of the newer model."""
import json, re, sys
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat'); sys.path.insert(0, '/opt/saga_loop/code')
import chat_format as CF
from datasets import load_dataset
from vllm import LLM, SamplingParams
from gsm_chat import pred
K = 'saga7b'; enc = CF.encoder(K)
ds = load_dataset('openai/gsm8k', 'main', split='test').select(range(200))
gold = [float(x['answer'].split('####')[-1].strip().replace(',', '')) for x in ds]
for name, exp in zip(sys.argv[1::2], sys.argv[2::2]):
    llm = LLM(exp, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.3, attention_backend='TRITON_ATTN', seed=1)
    tok = llm.get_tokenizer()
    outs = llm.generate([{'prompt_token_ids': CF.prompt_ids(K, [{'role': 'user', 'content': x['question']}], enc)} for x in ds],
                        SamplingParams(temperature=0.0, max_tokens=1024, stop_token_ids=[CF.END_ID[K], CF.EOT_ID[K]]))
    ok = cut = nopred = 0; L = []; bad = []
    for o, g, x in zip(outs, gold, ds):
        c = o.outputs[0]; t = tok.decode(list(c.token_ids), skip_special_tokens=True); p = pred(t); L.append(len(c.token_ids))
        cut += c.finish_reason != 'stop'; nopred += p is None
        try: good = p is not None and abs(float(p.replace(',', '').rstrip('.')) - g) < 1e-6
        except ValueError: good = False
        ok += good
        if not good and len(bad) < 2: bad.append((x['question'][:150], g, t[-400:]))
    print(f'DIAG {name}: acc {ok/2:.1f}% cut {cut} no_answer {nopred} median_tokens {sorted(L)[100]}')
    for q, g, t in bad: print('  Q:', q, '| gold', g); print('  A_tail:', repr(t))
    del llm; import gc, torch; gc.collect(); torch.cuda.empty_cache()
