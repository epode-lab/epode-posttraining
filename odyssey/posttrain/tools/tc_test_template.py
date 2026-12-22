#!/usr/bin/env python3
"""tc_test_template.py NORMALIZED.jsonl [N]: the Python renderer (OdyRenderer.render_tools) must give exactly the token ids of the Jinja chat
template (compat/chat_template.jinja through transformers apply_chat_template) on real function-calling conversations."""
import json, sys
sys.path.insert(0, "/data/pt/data")
from ody_chat import OdyRenderer
from transformers import PreTrainedTokenizerFast
R = OdyRenderer(); tok = PreTrainedTokenizerFast(tokenizer_file="/opt/fd1t/tok/bpe65536_r1.json"); tok.chat_template = open("/data/pt/compat/chat_template.jinja").read()
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; ok = bad = 0; first = None
for k, l in enumerate(open(sys.argv[1])):
    if k >= N * 7: break
    if k % 7: continue
    r = json.loads(l); msgs = []
    for m in r["messages"]:
        m2 = dict(role=m["role"], content=R.clean(m.get("content") or ""))
        if m.get("tool_calls"): m2["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]
        msgs.append(m2)
    a = tok.apply_chat_template(msgs, tools=r["tools"] or None, tokenize=True, add_generation_prompt=False); b = R.render_tools(r["messages"], r["tools"])[0]
    if a == b: ok += 1
    else:
        bad += 1
        if first is None:
            i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))); first = (r["src"], i, tok.convert_ids_to_tokens(a[max(0, i - 5):i + 5]), tok.convert_ids_to_tokens(b[max(0, i - 5):i + 5]))
print(f"TEMPLATE_TEST template == renderer on {ok}/{ok + bad} function-calling conversations"); 
if first: print("first difference:", first)
