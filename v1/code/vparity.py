"""vparity.py MODEL_DIR — greedy outputs of the HF release model vs the vLLM port (vgen) on 48 open prompts, 160 new tokens."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM
from chat_render import Renderer
import onpolicy_gen, vgen
M = sys.argv[1]; R = Renderer(os.path.join(M, "tokenizer.json"))
rows = [json.loads(l) for l in open("/opt/posttrain_v1/data/eval/open_prompts.jsonl")][:48]
pr = [R.prompt([{"role": "user", "content": r.get("prompt") or r["messages"][0]["content"]}]) for r in rows]
v = vgen.gen(None, R, pr, 160, 0, None, None)
m = AutoModelForCausalLM.from_pretrained(M, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
h = onpolicy_gen.gen(m, R, pr, 160, 48, torch.device("cuda"), None)
same = sum(a[0] == b[0] for a, b in zip(h, v)); pre = []
for a, b in zip(h, v):
    k = next((i for i, (x, y) in enumerate(zip(a[0], b[0])) if x != y), min(len(a[0]), len(b[0]))); pre.append(k / max(1, max(len(a[0]), len(b[0]))))
print(json.dumps(dict(prompts=len(pr), identical=same, mean_common_prefix=round(sum(pre) / len(pre), 3),
                      stop_agree=sum(a[1] == b[1] for a, b in zip(h, v)), hf_len=sum(a[2] for a in h), vllm_len=sum(b[2] for b in v))))
k = min(range(len(pre)), key=lambda i: pre[i]); print("most different:", repr(h[k][0][:300]), "|||", repr(v[k][0][:300]))
