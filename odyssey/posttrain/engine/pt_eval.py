#!/usr/bin/env python3
"""pt_eval.py: fast chat evaluation of Odyssey inside the training process (no reload, no conversion).

Suite F1 (greedy, Odyssey chat layout, stop ids 9 / 0 / 4):
  ifeval     541 official prompts, 1,024 new tokens; prompt-level and instruction-level strict accuracy (lm-eval checkers), stop and loop rate
  gsm8k      first 500 test problems, zero-shot chat, 512 new tokens; last number (or boxed value) against the gold answer
  math500    HuggingFaceH4/MATH-500, zero-shot chat, 768 new tokens; last boxed value (or last number) against the gold with math_verify
  humaneval  164 problems as a chat request, code block extracted and run against the official tests (10 s each)
  open       300 open prompts (200 English + 100 Chinese), 768 new tokens: natural stop rate, loop rate, mean length; samples kept for reading
Suite F2 adds (prompts and scoring as /opt/think/eval_think_fixed.py): mbpp (500 test problems, code run against the listed tests), mmlu (1,200 sampled
test questions, zero-shot, letter extracted from the reply), logiqa (651), gsm_plus (600 sampled), ceval (600 sampled C-Eval val questions asked in
Chinese), ifbench (300 prompts, strict and loose) and multi_if (150 English + 150 Chinese three-turn conversations), see pt_if_ext.py.
Results: dict of metrics; samples go to OUT.samples.jsonl. Scorers for maths and loops are those of posttrain_v1/code/chat_eval.py.
"""
import json, os, random, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import torch
sys.path.insert(0, "/data/posttrain_b300_backup/code"); sys.path.insert(0, "/opt/posttrain_v1/code"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from ody_chat import OdyRenderer, STOP_IDS

import glob
IFEVAL = (glob.glob("/data/pt/evaldata/ifeval_input_data.jsonl") + glob.glob("/opt/hf_home/hub/datasets--google--IFEval/snapshots/*/ifeval_input_data.jsonl") + glob.glob("/opt/hf_eval/**/ifeval_input_data.jsonl", recursive=True) + [""])[0]
OPEN = "/data/posttrain_b300_backup/data/eval/open_prompts.jsonl"


@torch.no_grad()
def generate(model, prompts, max_new, bs=128, budget=72000, temp=None):
    """prompts: list of id lists. Returns [(new ids up to the stop, stopped naturally)] in the input order. Greedy; batches of similar length,
    left-padded. A batch holds at most `bs` rows and at most `budget` tokens of (longest prompt + max_new) x rows, so long prompts go in
    small batches (128 long prompts at once ran the 94 GB card out of memory)."""
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i])); out = [None] * len(prompts); dev = next(model.parameters()).device; b = 0
    while b < len(order):
        L = len(prompts[order[b]]); n = max(1, min(bs, budget // (L + max_new))); idx = order[b:b + n]; b += n
        x = torch.zeros(len(idx), L, dtype=torch.long, device=dev); am = torch.zeros_like(x)
        for k, i in enumerate(idx):
            p = prompts[i]; x[k, L - len(p):] = torch.as_tensor(p, device=dev); am[k, L - len(p):] = 1
        kw = dict(sample_temperature=float(temp)) if temp else {}                # temp: sampling in the fast path (longctx/patch_sample.py); None = greedy
        o = model.generate(input_ids=x, attention_mask=am, max_new_tokens=max_new, do_sample=False, eos_token_id=STOP_IDS, pad_token_id=0, **kw)[:, L:].tolist()
        for k, i in enumerate(idx):
            ids = o[k]; cut = next((j for j, t in enumerate(ids) if t in STOP_IDS), None)
            out[i] = (ids[:cut] if cut is not None else ids, cut is not None)
    return out


_ANS = re.compile(r"(?:answer|correct (?:option|choice))\s*(?:is|:)[^A-Za-z\n]{0,14}(?:\\boxed\{)?\(?([A-J])\)?(?![A-Za-z])|\\boxed\{\(?([A-J])\)?\}|答案[是为：:\s]*[（(]?([A-J])")


def letter_new(a):
    """The chosen letter of a multiple-choice reply. 1. the LAST explicit statement ("the answer is (C)", "Answer: C", "the correct option is
    C", boxed C, "答案是 C"); 2. else the first "(C)" (answer-first replies such as "(C) Paris, because (A) ..."); 3. else the last standalone
    capital A-J of the last non-empty line. The rule used until 12-22 took the first standalone capital anywhere, so the article "A" or the
    pronoun "I" of a reasoning text could be read as the answer."""
    m = None
    for m in _ANS.finditer(a): pass
    if m: return next(g for g in m.groups() if g)
    p = re.search(r"\(([A-J])\)", a)
    if p: return p.group(1)
    lines = [l for l in a.strip().splitlines() if l.strip()]
    s = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z'’])", lines[-1]) if lines else []
    return s[-1] if s else None


def _run_code(prog, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=os.environ.get("TMPDIR", "/tmp")) as f: f.write(prog + "\n\nprint('__PT_PASS__')\n"); p = f.name   # passes only if the tests run to the end (sys.exit(0) in a reply is a fail)
    try:
        r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout, cwd=os.path.dirname(p)); r = (r.returncode == 0 and "__PT_PASS__" in r.stdout); return r
    except Exception: return False
    finally:
        try: os.unlink(p)
        except OSError: pass


def _code_of(reply, prompt, entry):
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", reply, re.S)
    code = max(blocks, key=len) if blocks else reply
    return code if re.search(rf"def\s+{re.escape(entry)}\s*\(", code) else prompt + "\n" + code


class OdyEval:
    def __init__(s, n_gsm=500, n_open=300):
        from datasets import load_dataset
        s.R = OdyRenderer(); s.tasks = {}
        P = lambda u: s.R.prompt([{"role": "user", "content": u}])
        try:
            s.ife = [json.loads(l) for l in open(IFEVAL)]; s.tasks["ifeval"] = [P(p["prompt"]) for p in s.ife]
        except Exception as e: print("ifeval not loaded:", repr(e)[:200])
        try:
            g = load_dataset("openai/gsm8k", "main", split="test").select(range(n_gsm)); s.gsm_gold = [a.split("####")[-1].strip().replace(",", "") for a in g["answer"]]
            s.tasks["gsm8k"] = [P(q) for q in g["question"]]
        except Exception as e: print("gsm8k not loaded:", repr(e)[:200])
        try:
            m5 = load_dataset("HuggingFaceH4/MATH-500", split="test"); s.m5_gold = list(m5["answer"]); s.tasks["math500"] = [P(q) for q in m5["problem"]]
        except Exception as e: print("math500 not loaded:", repr(e)[:200])
        try:
            he = load_dataset("openai/openai_humaneval", split="test"); s.he = [dict(r) for r in he]
            s.tasks["humaneval"] = [P("Complete the following Python function. Reply with the full function in one Python code block.\n\n```python\n" + r["prompt"].rstrip() + "\n```") for r in s.he]
        except Exception as e: print("humaneval not loaded:", repr(e)[:200])
        HE = "/opt/hf_eval/datasets"; rnd = random.Random(20261222); _ld = load_dataset
        def load_dataset(*a, cache_dir=None, **k):          # the two offline caches of this pod
            try: return _ld(*a, **k)
            except Exception: return _ld(*a, cache_dir=HE, **k)
        mcp = lambda q, opts: q.strip() + "\n\nAnswer choices:\n" + "\n".join(f"({'ABCDEFGHIJ'[i]}) {o}" for i, o in enumerate(opts))
        try:
            mb = load_dataset("google-research-datasets/mbpp", "full", split="test"); s.mbpp = [dict(r) for r in mb]
            s.tasks["mbpp"] = [P(r["text"] + " Your code should pass these tests:\n\n" + "\n".join(r["test_list"])) for r in s.mbpp]
        except Exception as e: print("mbpp not loaded:", repr(e)[:200])
        try:
            d = []
            for c in sorted(os.path.basename(x) for x in glob.glob(HE + "/cais___mmlu/*") if os.path.isdir(x) and os.path.basename(x) not in ("all", "auxiliary_train")):
                d += list(load_dataset("cais/mmlu", c, split="test"))
            d = rnd.sample(d, 1200); s.mmlu_gold = ["ABCD"[x["answer"]] for x in d]; s.tasks["mmlu"] = [P(mcp(x["question"], x["choices"])) for x in d]
        except Exception as e: print("mmlu not loaded:", repr(e)[:200])
        try:
            lq = load_dataset("EleutherAI/logiqa", split="test"); s.lq_gold = []; pr = []
            for x in lq:
                pr.append(P(mcp(x["context"].strip() + "\n\n" + x["question"].strip(), [o.strip() for o in x["options"]]))); s.lq_gold.append(str(x["label"]).strip().upper())
            s.tasks["logiqa"] = pr
        except Exception as e: print("logiqa not loaded:", repr(e)[:200])
        try:
            gp = [x for x in load_dataset("qintongli/GSM-Plus", split="test") if x["answer"] not in (None, "None", "")]; gp = rnd.sample(gp, 600)
            s.gp_gold = [str(x["answer"]).replace(",", "") for x in gp]; s.tasks["gsm_plus"] = [P(x["question"]) for x in gp]
        except Exception as e: print("gsm_plus not loaded:", repr(e)[:200])
        try:
            CE = "/opt/posttrain_v1/hf_datasets/ceval___ceval-exam"; d = []
            for c in sorted(x for x in os.listdir(CE) if os.path.isdir(os.path.join(CE, x))): d += list(load_dataset("ceval/ceval-exam", c, split="val"))
            d = rnd.sample(d, min(600, len(d))); s.ce_gold = [x["answer"].strip() for x in d]
            s.tasks["ceval"] = [P(x["question"].strip() + "\n\nA. " + str(x["A"]) + "\nB. " + str(x["B"]) + "\nC. " + str(x["C"]) + "\nD. " + str(x["D"]) + "\n\n请直接回答正确选项的字母。") for x in d]
        except Exception as e: print("ceval not loaded:", repr(e)[:200])
        try:
            import pt_tools_eval
            s.bfcl = pt_tools_eval.BFCL(s.R); s.tasks["bfcl"] = s.bfcl.prompts()
        except Exception as e: print("bfcl not loaded:", repr(e)[:200])
        try:
            import pt_if_ext
            s.ifb = pt_if_ext.IFBench(); s.tasks["ifbench"] = [P(p) for p in s.ifb.prompts()]
        except Exception as e: print("ifbench not loaded:", repr(e)[:200])
        try:
            import pt_if_ext
            s.mif = pt_if_ext.MultiIF(); s.tasks["multi_if"] = []
        except Exception as e: print("multi_if not loaded:", repr(e)[:200])
        try:
            s.open = [json.loads(l) for l in open(os.environ.get("OPEN_PROMPTS", OPEN))][:n_open]
            s.tasks["open"] = [P(o.get("prompt") or o["messages"][0]["content"]) for o in s.open]
        except Exception as e: print("open prompts not loaded:", repr(e)[:200])

    def run(s, model, out=None, tasks=None, bs=128):
        import chat_eval
        res = {}; samples = []; t_all = time.time(); ntok = 0
        MAXNEW = dict(ifeval=1024, gsm8k=512, math500=768, humaneval=768, open=768, mbpp=640, mmlu=256, logiqa=256, gsm_plus=512, ceval=128, ifbench=1024, bfcl=384)
        for name in (tasks or list(s.tasks)):
            if name not in s.tasks and name != "multi_if": print("task not loaded:", name); continue
            if name == "multi_if":                                 # three turns, each conditioned on the model's own earlier replies
                t0 = time.time(); cnt = [0]
                def gen(hists):
                    o = generate(model, [s.R.prompt(h) for h in hists], 768, bs); cnt[0] += sum(len(i) for i, _ in o); return [s.R.reply_text(i) for i, _ in o]
                r, rec = s.mif.run(gen); r["multi_if_s"] = round(time.time() - t0, 1); res.update(r); ntok += cnt[0]
                samples += [dict(task="multi_if", i=i, **x) for i, x in enumerate(rec)]; continue
            t0 = time.time(); o = generate(model, s.tasks[name], MAXNEW[name], bs); txt = [s.R.reply_text(ids) for ids, _ in o]; stop = [st for _, st in o]
            n = len(o); ntok += sum(len(ids) for ids, _ in o); base = {f"{name}_stop": round(100 * sum(stop) / n, 2), f"{name}_loop": round(100 * sum(chat_eval.loops(t) for t in txt) / n, 2),
                                                                        f"{name}_len": round(sum(len(ids) for ids, _ in o) / n, 1)}
            if name == "ifeval":
                from lm_eval.tasks.ifeval import instructions_registry as IR
                pl, il = [], []
                for p, t in zip(s.ife, txt):
                    ok = []
                    for iid, kw in zip(p["instruction_id_list"], p["kwargs"]):
                        inst = IR.INSTRUCTION_DICT[iid](iid); inst.build_description(**{k: v for k, v in kw.items() if v is not None})
                        a = inst.get_instruction_args()
                        if a and "prompt" in a: inst.build_description(prompt=p["prompt"])
                        ok.append(bool(t.strip() and inst.check_following(t)))
                    pl.append(all(ok)); il += ok
                base.update(ifeval_p=round(100 * sum(pl) / len(pl), 2), ifeval_i=round(100 * sum(il) / len(il), 2)); marks = pl
            elif name == "gsm8k":
                marks = [chat_eval.correct(t, g) for t, g in zip(txt, s.gsm_gold)]; base["gsm8k"] = round(100 * sum(marks) / n, 2)
            elif name == "math500":
                marks = [chat_eval.correct(t, g) for t, g in zip(txt, s.m5_gold)]; base["math500"] = round(100 * sum(marks) / n, 2)
            elif name == "humaneval":
                progs = [_code_of(t, r["prompt"], r["entry_point"]) + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n" for t, r in zip(txt, s.he)]
                with ThreadPoolExecutor(32) as ex: marks = list(ex.map(_run_code, progs))
                base["humaneval"] = round(100 * sum(marks) / n, 2)
            elif name == "mbpp":
                progs = [(max(re.findall(r"```(?:python|py)?\n(.*?)```", t, re.S), key=len) if "```" in t and re.findall(r"```(?:python|py)?\n(.*?)```", t, re.S) else t) + "\n\n" + "\n".join(r["test_list"]) + "\n" for t, r in zip(txt, s.mbpp)]
                with ThreadPoolExecutor(32) as ex: marks = list(ex.map(_run_code, progs))
                base["mbpp"] = round(100 * sum(marks) / n, 2)
            elif name in ("mmlu", "logiqa"):
                letter = letter_new
                gold = s.mmlu_gold if name == "mmlu" else s.lq_gold; marks = [letter(t) == g for t, g in zip(txt, gold)]; base[name] = round(100 * sum(marks) / n, 2)
            elif name == "ceval":
                def zletter(a):
                    m = re.search(r"(?:答案|选项|选择|选)[是为：:\s]*[（(]?([A-D])", a) or re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", a); return m.group(1) if m else None
                marks = [zletter(t) == g for t, g in zip(txt, s.ce_gold)]; base["ceval"] = round(100 * sum(marks) / n, 2)
            elif name == "bfcl":
                r, rec = s.bfcl.score(txt); base.update(r); samples += [dict(task="bfcl", i=i, **x) for i, x in enumerate(rec)]; res.update(base); res["bfcl_s"] = round(time.time() - t0, 1); continue
            elif name == "ifbench":
                r, marks = s.ifb.score(txt); base.update(r)
            elif name == "gsm_plus":
                marks = [chat_eval.correct(t, g) for t, g in zip(txt, s.gp_gold)]; base["gsm_plus"] = round(100 * sum(marks) / n, 2)
            else: marks = [None] * n
            base[f"{name}_s"] = round(time.time() - t0, 1); res.update(base)
            samples += [dict(task=name, i=i, reply=t, stop=st, ok=mk) for i, (t, st, mk) in enumerate(zip(txt, stop, marks))]
        res.update(eval_seconds=round(time.time() - t_all, 1), eval_new_tokens=ntok, eval_tok_s=round(ntok / max(1e-9, time.time() - t_all)))
        if out:
            json.dump(res, open(out, "w"), indent=1)
            with open(out.replace(".json", "") + ".samples.jsonl", "w") as f:
                for x in samples: f.write(json.dumps(x, ensure_ascii=False) + "\n")
        return res
