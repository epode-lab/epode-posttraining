#!/usr/bin/env python3
"""judge_ds.py A_JSON B_JSON OUT_JSON (A40, 2026-12-09): blind pairwise judge (DeepSeek v4-pro) of two chat_eval_en.py outputs on the same
prompts ("open" single-turn and "multi" last turns). Order is randomised per item; the judge sees the conversation so far and the two
replies, and picks the better one for a user who wants a direct, natural, correct answer (criteria: understands the intent, correct and
useful, gets to the point, sounds like a person rather than a template / AI boilerplate, no repetition, appropriate length). Ties allowed.
Prints win / tie / loss of B against A overall and per source. Key from /root/.epode_secrets/deepseek_key (never printed)."""
import concurrent.futures as cf, json, random, sys, time, urllib.request
A, B, OUT = sys.argv[1:4]
KEY = open("/root/.epode_secrets/deepseek_key").read().strip()
a, b = json.load(open(A)), json.load(open(B))
RUBRIC = ("You compare two assistant replies for the same user. The user wants a direct, natural, correct answer. Judge, in order of "
          "importance: (1) understands what the user actually wants; (2) correct, faithful, useful; (3) gets to the point without filler, "
          "preamble, closing offers or restating the question; (4) sounds like a knowledgeable person, not a template or an AI; (5) no "
          "repetition, sensible length and formatting. Return JSON {\"winner\": \"1\" | \"2\" | \"tie\", \"why\": short reason}.")


def api(msgs, tries=6):
    body = json.dumps({"model": "deepseek-v4-pro", "messages": msgs, "max_tokens": 300, "temperature": 0.0,
                       "response_format": {"type": "json_object"}}).encode()
    for t in range(tries):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}), timeout=180))
            return json.loads(r["choices"][0]["message"]["content"])
        except Exception:
            time.sleep(3 * 2 ** t)
    return None


pairs = []
for x, y in zip(a["items"].get("open", []), b["items"].get("open", [])):
    assert x["prompt"] == y["prompt"]; pairs.append(("open:" + x["src"], [{"role": "user", "content": x["prompt"]}], x["reply"], y["reply"]))
ca, cb = a["items"].get("multi", {}).get("conversations", []), b["items"].get("multi", {}).get("conversations", [])
for x, y in zip(ca, cb):
    if len(x) >= 2 and len(y) >= 2:   # judge the last turn, each model with its own history
        hist = "\n".join(f"{m['role']}: {m['content']}" for m in x[:-1])
        pairs.append(("multi", [{"role": "user", "content": x[-2]["content"]}], x[-1]["content"], y[-1]["content"], hist))
rnd = random.Random(0)


def one(p):
    src, conv, ra, rb = p[:4]; flip = rnd.random() < 0.5
    r1, r2 = (rb, ra) if flip else (ra, rb)
    ctx = (f"Earlier conversation (from model 1's run):\n{p[4]}\n\n" if len(p) > 4 else "")
    msg = f"{ctx}User's latest message:\n<<<\n{conv[-1]['content']}\n>>>\n\nReply 1:\n<<<\n{r1}\n>>>\n\nReply 2:\n<<<\n{r2}\n>>>"
    j = api([{"role": "system", "content": RUBRIC}, {"role": "user", "content": msg}])
    if not j: return src, None, ""
    w = str(j.get("winner", "tie")).strip()
    res = "tie" if w not in ("1", "2") else (("B" if w == "2" else "A") if not flip else ("B" if w == "1" else "A"))
    return src, res, j.get("why", "")


with cf.ThreadPoolExecutor(32) as ex: out = list(ex.map(one, pairs))
agg = {}
for src, r, _ in out:
    if r is None: continue
    for k in ("ALL", src.split(":")[0]):
        d = agg.setdefault(k, dict(B=0, A=0, tie=0)); d[r] += 1
SC = {k: dict(n=sum(d.values()), B_win=round(100 * d["B"] / sum(d.values()), 1), tie=round(100 * d["tie"] / sum(d.values()), 1),
              A_win=round(100 * d["A"] / sum(d.values()), 1)) for k, d in agg.items()}
json.dump(dict(A=A, B=B, scores=SC, items=[dict(src=s, result=r, why=w) for s, r, w in out]), open(OUT, "w"), indent=1)
for k, v in SC.items(): print("JUDGE", k, json.dumps(v), flush=True)
