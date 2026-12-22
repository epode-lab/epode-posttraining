"""vlogp.py MODEL_DIR — teacher-forced log-probabilities of the same token sequences under the HF release model and the vLLM port."""
import json, math, os, sys, urllib.request, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM
from chat_render import Renderer
M = sys.argv[1]; R = Renderer(os.path.join(M, "tokenizer.json")); URL = os.environ.get("VGEN_URL", "http://127.0.0.1:8411/v1/completions")
rows = [json.loads(l) for l in open("/opt/posttrain_v1/data/mix_note_v1_50m/rows_train.jsonl")][:24]
seqs = [R.render(r["messages"])[0][:700] for r in rows]
m = AutoModelForCausalLM.from_pretrained(M, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
d_all, top_agree, n = [], 0, 0
for s in seqs:
    with torch.no_grad():
        lp = torch.log_softmax(m(torch.tensor([s], device="cuda")).logits[0, :-1].float(), -1)
    h = lp.gather(1, torch.tensor(s[1:], device="cuda")[:, None])[:, 0].tolist(); hm = lp.argmax(-1).tolist()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(dict(model="m", prompt=s, max_tokens=1, prompt_logprobs=1, temperature=0)).encode(),
                                                                  headers={"Content-Type": "application/json"})).read())
    pl = r["choices"][0]["prompt_logprobs"][1:]
    v = [p[str(t)]["logprob"] for p, t in zip(pl, s[1:])]
    vtop = [max(p.items(), key=lambda kv: kv[1]["logprob"])[0] for p in pl]
    d_all += [abs(a - b) for a, b in zip(h, v)]; top_agree += sum(str(a) == b for a, b in zip(hm, vtop)); n += len(v)
d_all.sort()
print(json.dumps(dict(tokens=n, mean_abs_logprob_diff=round(sum(d_all) / n, 4), p99=round(d_all[int(0.99 * n)], 4), max=round(d_all[-1], 3),
                      argmax_agree=round(top_agree / n, 4), hf_mean_nll=round(-sum(h) / len(h), 3))))
