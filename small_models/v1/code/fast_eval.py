"""fast_eval.py MODEL_DIR NAME — screening evaluation through a running vLLM server (VGEN_URL): the chat metrics of chat_eval.py
(GSM8K chat, MATH-500, 300 open prompts: stop / loop / length) with generation through vgen.gen, and IFEval on the 541 official
prompts in the model's chat format (greedy, 1,024 new tokens) scored with the IFEval checkers the way lm-eval's strict score does
(each instruction built from its kwargs, plus the prompt for instructions that take it). Writes evals/fchat_NAME.json and
evals/fifeval_NAME.json. Used to rank candidates quickly; a candidate that passes is then evaluated with the HF suite."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformers, vgen, chat_eval
from chat_render import Renderer
from chat_eval import loops
chat_eval.generate = lambda model, R, prompts, max_new, bs, dev: vgen.gen(model, R, prompts, max_new, bs, dev, None)
transformers.AutoModelForCausalLM.from_pretrained = staticmethod(lambda *a, **k: vgen._Stub())
M, NAME = sys.argv[1], sys.argv[2]; E = "/opt/posttrain_v1/evals"
chat_eval.main(M, f"{E}/fchat_{NAME}.json", 300)
from lm_eval.tasks.ifeval import instructions_registry as IR
R = Renderer(os.path.join(M, "tokenizer.json"))
P = [json.loads(l) for l in open("/opt/hf_home/hub/datasets--google--IFEval/snapshots/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl")]
t0 = time.time(); o = vgen.gen(None, R, [R.prompt([{"role": "user", "content": p["prompt"]}]) for p in P], 1024, 0, None, None)
pl, il, stop = [], [], 0
for p, (text, st, n) in zip(P, o):
    ok = []
    for iid, kw in zip(p["instruction_id_list"], p["kwargs"]):
        inst = IR.INSTRUCTION_DICT[iid](iid)
        inst.build_description(**{k: v for k, v in kw.items() if v is not None})
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=p["prompt"])
        ok.append(bool(text.strip() and inst.check_following(text)))
    pl.append(all(ok)); il += ok; stop += st
res = dict(ifeval_p=round(100 * sum(pl) / len(pl), 2), ifeval_i=round(100 * sum(il) / len(il), 2), ifeval_stop=round(100 * stop / len(P), 2),
           ifeval_loop=round(100 * sum(loops(t) for t, _, _ in o) / len(o), 2), seconds=round(time.time() - t0), model=M)
json.dump(res, open(f"{E}/fifeval_{NAME}.json", "w"), indent=1)
print(json.dumps(res), flush=True)
