#!/usr/bin/env python3
"""pt_sample.py POOL.jsonl OUT.jsonl K [N] [TEMP] [MAX_NEW]: K sampled answers per problem from the running vLLM server (sampler/serve.sh), each one
verified. For reward-filtered training and RL with verifiable rewards. PT_VLLM_URL may list several replicas (comma-separated).

POOL rows: {"id", "kind": "math" | "code" | "if", "prompt" (user text),
            math: "gold" (final answer);  code: "tests" (python asserts, run after the reply's code);  if: "instruction_id_list" + "kwargs"}
OUT rows:  the pool row + "samples": [{"text", "finish", "ok", "n_tok"}]  (ok = verified correct / all constraints followed, stopped naturally, no loop)
Prompts are sent as token ids in the Odyssey chat layout (ending with <|assistant|>); stop ids 9, 0, 4. Up to PT_CONC requests in flight."""
import json, os, random, re, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.environ.get("PT_LIB", "/data/posttrain_b300_backup/code:/opt/posttrain_v1/code:/opt/posttrain_v1/pylib")   # where chat_eval / if_round live
sys.path[:0] = [os.path.join(HERE, "..", "data")] + [d for d in LIB.split(":") if d]
from ody_chat import OdyRenderer
URLS = os.environ.get("PT_VLLM_URL", "http://127.0.0.1:8399/v1/completions").split(",")   # several replicas: comma-separated, used round-robin
CONC = int(os.environ.get("PT_CONC", "256")); MODEL = os.environ.get("PT_VLLM_MODEL", "odyssey")


def request(ids, k, temp, max_new, j=0):
    URL = URLS[j % len(URLS)]
    body = {"model": MODEL, "prompt": ids, "n": k, "temperature": temp, "top_p": 0.95, "max_tokens": max_new, "stop_token_ids": [9, 0, 4], "skip_special_tokens": False}
    err = None
    for attempt in range(5):
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=3600)
            ch = sorted(json.load(r)["choices"], key=lambda c: c["index"])
            return [(c["text"], c.get("finish_reason")) for c in ch]
        except Exception as e:
            err = e; time.sleep(5 * (attempt + 1))
    raise err


def run_code(prog, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=os.environ.get("TMPDIR", "/tmp")) as f: f.write(prog + "\n\nprint('__PT_PASS__')\n"); p = f.name   # passes only if the tests run to the end (sys.exit(0) in a reply is a fail)
    try:
        r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout, cwd=os.path.dirname(p)); r = (r.returncode == 0 and "__PT_PASS__" in r.stdout); return r
    except Exception: return False
    finally:
        try: os.unlink(p)
        except OSError: pass


def code_of(reply):
    b = re.findall(r"```(?:python|py)?\n(.*?)```", reply, re.S)
    return max(b, key=len) if b else reply


def main(pool, out, k, n=0, temp=0.8, max_new=640):
    import chat_eval, if_round
    R = OdyRenderer(); rows = [json.loads(l) for l in open(pool)]
    if n: random.Random(1).shuffle(rows); rows = rows[:n]
    prompts = [R.prompt([{"role": "user", "content": r["prompt"]}]) for r in rows]; t0 = time.time(); st = dict(problems=len(rows), samples=0, ok=0, solved=0, tokens=0)
    with ThreadPoolExecutor(CONC) as ex, ThreadPoolExecutor(32) as cx, open(out, "w") as f:
        futs = [ex.submit(request, p, k, temp, max_new, j) for j, p in enumerate(prompts)]
        for r, fu in zip(rows, futs):
            res = fu.result(); texts = [t.replace("<|reserved_0|>", "").replace("<|eot|>", "").replace("<|user|>", "").lstrip("\n").rstrip() for t, _ in res]
            fin = [fr == "stop" for _, fr in res]
            if r["kind"] == "math": ok = [chat_eval.correct(t, r["gold"]) for t in texts]                    # main thread: math_verify uses signals
            elif r["kind"] == "code": ok = list(cx.map(run_code, [code_of(t) + "\n\n" + r["tests"] + "\n" for t in texts]))
            else: ok = [bool(t.strip()) and bool(if_round.follows(r, t)) for t in texts]
            sm = []
            for t, fi, o in zip(texts, fin, ok):
                good = bool(o) and fi and not chat_eval.loops(t); nt = len(R.enc(t)); sm.append(dict(text=t, finish=fi, ok=good, n_tok=nt)); st["samples"] += 1; st["ok"] += good; st["tokens"] += nt
            st["solved"] += any(x["ok"] for x in sm); f.write(json.dumps({**r, "samples": sm}, ensure_ascii=False) + "\n")
    st.update(seconds=round(time.time() - t0, 1), tok_s=round(st["tokens"] / max(1e-9, time.time() - t0)), ok_rate=round(st["ok"] / max(1, st["samples"]), 4), solved_rate=round(st["solved"] / max(1, len(rows)), 4))
    print("PT_SAMPLE", json.dumps(st), flush=True); return st


if __name__ == "__main__":
    a = sys.argv; main(a[1], a[2], int(a[3]), int(a[4]) if len(a) > 4 else 0, float(a[5]) if len(a) > 5 else 0.8, int(a[6]) if len(a) > 6 else 640)
