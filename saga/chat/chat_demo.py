"""Quick chat demo of a Saga chat export (2026-11-27): a few everyday prompts, chat_format rendering as trained, T 0.7."""
import json, sys
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import chat_format as CF
from vllm import LLM, SamplingParams
K = 'saga7b'; enc = CF.encoder(K)
P = [[{'role': 'user', 'content': '你好！你是谁？能做些什么？'}],
     [{'role': 'user', 'content': 'Explain what a black hole is to a 10-year-old, in under 100 words.'}],
     [{'role': 'user', 'content': 'A shop sells pens at $3 each and notebooks at $5 each. Tom buys 4 pens and some notebooks and pays $37 in total. How many notebooks did he buy?'}],
     [{'role': 'user', 'content': 'Write a Python function that checks whether a string is a palindrome, ignoring spaces and case.'}],
     [{'role': 'user', 'content': 'What are three tips for sleeping better?'},
      {'role': 'assistant', 'content': '1. Keep a consistent sleep schedule.\n2. Avoid screens an hour before bed.\n3. Keep your bedroom cool, dark and quiet.'},
      {'role': 'user', 'content': 'Which of those is the most important, and why? Answer in two sentences.'}],
     [{'role': 'user', 'content': '用三句话介绍一下北京。'}],
     [{'role': 'user', 'content': 'Write a haiku about autumn rain.'}]]
llm = LLM(sys.argv[1], dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.12, attention_backend='TRITON_ATTN', seed=7, enforce_eager=True)
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=600, seed=7, stop_token_ids=[CF.END_ID[K], CF.EOT_ID[K]])
outs = llm.generate([{'prompt_token_ids': CF.prompt_ids(K, m, enc)} for m in P], sp)
for m, o in zip(P, outs):
    c = o.outputs[0]
    print('=' * 70); print('USER:', m[-1]['content']); print('-' * 30, f'[{len(c.token_ids)} tokens, finish={c.finish_reason}]')
    print(tok.decode(list(c.token_ids), skip_special_tokens=True).strip())
