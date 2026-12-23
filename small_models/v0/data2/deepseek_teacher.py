#!/usr/bin/env python3
"""DeepSeek API as the IF-RL rescue teacher (replaces the local Qwen3-30B for all-fail prompts).
Reads the key from /root/.deepseek.env (DEEPSEEK_API_KEY=...; never printed or logged).
usage: deepseek_teacher.py gen  IN.jsonl OUT.jsonl [N_LIMIT] [K_SAMPLES]   requests {"id","messages","max_new"} -> gen.py format
       deepseek_teacher.py score ROUND OUT.jsonl [QWEN_OUT.jsonl]          IFEval-checker pass rate of the teacher answers
       deepseek_teacher.py merge ROUND DS_OUT.jsonl   -> pairs_ROUND.teacher_out.jsonl (Qwen original kept as .teacher_out_qwen.jsonl):
         per prompt the shortest DeepSeek answer that passes the checker and the length cap goes first (ifrl.assemble reads
         outputs[0]); prompts where no DeepSeek sample passes keep the Qwen answer
gen: K_SAMPLES > 1 samples at temperature 0.7 (best-of-K for the checker); 1 = greedy. Resumable (skips ids already written)."""
import json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

URL = "https://api.deepseek.com/chat/completions"
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")


def key():
    for l in open("/root/.deepseek.env"):
        if l.strip().startswith("DEEPSEEK_API_KEY="):
            return l.strip().split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("DEEPSEEK_API_KEY missing in /root/.deepseek.env")


def call(k, messages, max_new, temp):
    body = json.dumps(dict(model=MODEL, messages=messages, max_tokens=max_new, temperature=temp, stream=False)).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer " + k})
            with urllib.request.urlopen(req, timeout=300) as r:
                j = json.loads(r.read())
            c = j["choices"][0]
            return c["message"]["content"] or "", ("stop" if c.get("finish_reason") == "stop" else "length"), j.get("usage", {})
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 402, 403):
                raise SystemExit(f"DeepSeek API error {e.code}: {e.read()[:300]!r}")
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return "", "error", {}


def gen(inp, out, limit=0, ks=1):
    k = key()
    rows = [json.loads(l) for l in open(inp)]
    rows = rows[:limit] if limit else rows
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    rows = [r for r in rows if r["id"] not in done]
    temp = 0.0 if ks == 1 else 0.7
    tok = [0, 0]
    def one(r):
        res = [call(k, r["messages"], r.get("max_new", 1536), temp) for _ in range(ks)]
        for _, _, u in res:
            tok[0] += u.get("prompt_tokens", 0); tok[1] += u.get("completion_tokens", 0)
        return dict(id=r["id"], outputs=[x[0] for x in res], finish=[x[1] for x in res])
    t0 = time.time()
    with open(out, "a") as f, ThreadPoolExecutor(int(os.environ.get("DS_THREADS", "16"))) as ex:
        for o in ex.map(one, rows):
            f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush()
    print(json.dumps(dict(DS_GEN=len(rows), samples=ks, seconds=round(time.time() - t0, 1), prompt_tokens=tok[0], completion_tokens=tok[1])))


def score(rnd, out, qwen=None):
    sys.path.insert(0, "/opt/epode_data2/code/data2")
    import ifrl
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"/opt/epode_data2/pairs_{rnd}.prompts.jsonl")}
    def rate(path, ids=None):
        n = ok = 0; why = {}
        for l in open(path):
            o = json.loads(l)
            if ids is not None and o["id"] not in ids:
                continue
            n += 1
            res = [ifrl.check(P[o["id"]], y, f) for y, f in zip(o["outputs"], o["finish"])]
            if any(r is None for r in res):
                ok += 1
            else:
                why[res[0]] = why.get(res[0], 0) + 1
        return n, ok, why
    n, ok, why = rate(out)
    print(json.dumps(dict(teacher="deepseek", n=n, pass_=ok, pass_rate=round(ok / max(n, 1), 3), fail_reasons=why)))
    if qwen:
        ids = {json.loads(l)["id"] for l in open(out)}
        n, ok, why = rate(qwen, ids)
        print(json.dumps(dict(teacher="qwen3_30b_same_prompts", n=n, pass_=ok, pass_rate=round(ok / max(n, 1), 3), fail_reasons=why)))


def merge(rnd, ds):
    import shutil
    sys.path.insert(0, "/opt/epode_data2/code/data2")
    import ifrl
    D = "/opt/epode_data2"
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{rnd}.prompts.jsonl")}
    tq, tqb = f"{D}/pairs_{rnd}.teacher_out.jsonl", f"{D}/pairs_{rnd}.teacher_out_qwen.jsonl"
    if not os.path.exists(tqb):
        shutil.copy(tq, tqb)
    Q = {json.loads(l)["id"]: json.loads(l) for l in open(tqb)}
    n_ds = n_q = 0
    with open(tq + ".tmp", "w") as f:
        for l in open(ds):
            o = json.loads(l); r = P[o["id"]]
            cap = max(1600, 1.6 * ifrl.long_need(r["checks"][-1]))
            ok = [(len(y), y, fin) for y, fin in zip(o["outputs"], o["finish"]) if ifrl.check(r, y, fin) is None and len(y) <= cap]
            if ok:
                _, y, fin = min(ok); f.write(json.dumps(dict(id=o["id"], outputs=[y], finish=[fin], teacher="deepseek"), ensure_ascii=False) + "\n"); n_ds += 1
            elif o["id"] in Q:
                f.write(json.dumps(dict(Q[o["id"]], teacher="qwen3_30b"), ensure_ascii=False) + "\n"); n_q += 1
    os.replace(tq + ".tmp", tq)
    print(json.dumps(dict(DS_MERGE=rnd, deepseek_pass=n_ds, kept_qwen=n_q)))


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(sys.argv[5]) if len(sys.argv) > 5 else 1)
    elif sys.argv[1] == "merge":
        merge(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
