import json
from vllm import LLM, SamplingParams
llm = LLM('/opt/saga_import/hf_x24q', dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.12, enforce_eager=True)
sp = SamplingParams(temperature=0, max_tokens=60, stop_token_ids=[0, 9])
ps = ['The capital of France is', 'def fibonacci(n):\n', 'Question: What is 17 * 23?\nAnswer:', '中国的首都是']
for p, o in zip(ps, llm.generate(ps, sp)):
    print('PROMPT', repr(p)); print('OUT', repr(o.outputs[0].text[:200]))
print('SMOKE_OK')
