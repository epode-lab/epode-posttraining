#!/usr/bin/env python3
"""test_template.py: (1) is enc("\\n" + text) == enc("\\n") + enc(text) for this tokenizer (decides whether the generation prompt may end with the
newline)?  (2) does the Jinja chat template give exactly the token ids of data/ody_chat.py on real conversations?  (3) show a tool-call rendering."""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "data"))
from ody_chat import OdyRenderer, ASSISTANT
from transformers import PreTrainedTokenizerFast
R = OdyRenderer(); tok = PreTrainedTokenizerFast(tokenizer_file="/opt/fd1t/tok/bpe65536_r1.json"); tok.chat_template = open(os.path.join(HERE, "chat_template.jinja")).read()
rows = [json.loads(l) for i, l in zip(range(4000), open("/data/posttrain_b300_backup/data/teacher_v1/teacher_out_all.jsonl"))] + [json.loads(l) for i, l in zip(range(1500), open("/data/posttrain_b300_backup/data/teacher_v1_zh/teacher_out.jsonl"))]
convs = [r["teacher"]["messages"] for r in rows if r.get("teacher", {}).get("messages")]
nl = R.enc("\n"); same = tot = 0
for c in convs:
    for m in c:
        t = R.clean(m["content"]); tot += 1; same += R.enc("\n" + t) == nl + R.enc(t)
print(f"(1) newline joins: enc('\\n'+text) == enc('\\n')+enc(text) in {same}/{tot} messages ({100*same/tot:.2f}%)")
ok = bad = 0; ex = None
for c in convs:
    c2 = [dict(role=m["role"], content=R.clean(m["content"])) for m in c]
    a = tok.apply_chat_template(c2, tokenize=True, add_generation_prompt=False); b = R.render(c2)[0]
    if a == b: ok += 1
    else:
        bad += 1; ex = ex or (c2, a, b)
    p1 = tok.apply_chat_template(c2[:-1], tokenize=True, add_generation_prompt=True); p2 = R.prompt(c2[:-1]) + nl
    if p1 != p2: bad += 1; ex = ex or (c2[:-1], p1, p2)
print(f"(2) template == renderer on {ok}/{ok + bad} conversations (incl. generation prompts with the newline)")
if ex:
    c2, a, b = ex; i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))); print("   first difference at", i, "| template:", tok.convert_ids_to_tokens(a[max(0, i-4):i+4]), "| renderer:", tok.convert_ids_to_tokens(b[max(0, i-4):i+4]))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]
msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What's the weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}}]},
        {"role": "tool", "content": "{\"temp\": 7, \"sky\": \"cloudy\"}"}, {"role": "assistant", "content": "It is 7 °C and cloudy in Paris."}]
print("(3) tool rendering:\n" + tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False))
ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True); print("   tokens:", len(ids), "| special ids present:", sorted(set(i for i in ids if i < 16)))
