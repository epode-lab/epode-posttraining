#!/usr/bin/env python3
"""pref_prompts.py OUT_JSONL (A40, 2026-12-09): prompt pool for the on-policy preference stage after v3a, with what the scorer needs.
Mostly train-split items not in the SFT data (other rows / new seeds), so the policy has not seen these exact prompts:
  calc      GSM8K train under a tool list; expect: a calculator call whose expression evaluates to one of the annotated step values
  toolace / apigen   rows whose first user message is not in public_sft.jsonl; expect: the reference first call names (+ arguments)
  weather / units / time   programmatic, new seed; expect the tool name and the key argument
  notool    smoltalk magpie / systemchats prompts under a tool list; expect: no call, a direct reply
  rag       SQuAD v2 / HotpotQA / SciQ train with distractors (gen_rag_mem_pro.build, new seed); expect answer span + cited doc, or
            "not in the documents"
  mem       memory conversations with a new seed; expect the remembered fact values
Each line: {"id", "kind", "prompt": [messages up to the user turn to answer], "expect": {...}}."""
import ast, glob, json, random, re, sys
import pyarrow.parquet as pq
sys.path.insert(0, "/opt/tmp/chat_en")
OUT = sys.argv[1]
sys.argv = ["gen_rag_mem_pro.py", "/dev/null", "/dev/null"]
import gen_rag_mem_pro as G          # functions only (its main() is guarded)
from tools_common import CITIES, UNITS, UNIT_WORDS, system_prompt, tool_set
H = "/opt/hf_home/hub"; rnd = random.Random(777); out = []


def add(kind, prompt, expect):
    out.append(dict(id=f"{kind}-{len(out)}", kind=kind, prompt=prompt, expect=expect))


def rows(pattern):
    r = []
    for f in sorted(glob.glob(pattern)): r += pq.read_table(f).to_pylist()
    return r


# ---- calculator (GSM8K)
ANN = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
for r in rnd.sample(rows(f"{H}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet"), 1500):
    vals = [v.strip() for _, v in ANN.findall(r["answer"])]
    if not vals: continue
    final = r["answer"].split("####")[-1].strip().replace(",", "")
    add("calc", [{"role": "system", "content": system_prompt(tool_set(["calculator"], rnd), rnd)}, {"role": "user", "content": r["question"]}],
        dict(tool="calculator", step_values=vals, final=final))

# ---- public tool data not used in SFT
used = set()
for l in open("/opt/tmp/chat_en/public_sft.jsonl"):
    r = json.loads(l); u = next((m["content"] for m in r["messages"] if m["role"] == "user"), None)
    if u: used.add(u.strip()[:200])
INTROS = ["You are a helpful assistant with access to tools.", "You are a concise assistant that can call tools."]
RULE = ("To use tools, reply with only <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> lines. Tool results come back as "
        "<tool_result>...</tool_result>. Use a tool only when it is needed; otherwise answer directly.")


def sysmsg(tools):
    return {"role": "system", "content": "\n".join([rnd.choice(INTROS), RULE, "Tools:"] + [json.dumps({k: t[k] for k in ("name", "description", "parameters") if k in t}, ensure_ascii=False) for t in tools])}


A = rows(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data/apigen-80k/train-*.parquet"); rnd.shuffle(A); k = 0
for r in A:
    if k >= 1500: break
    ms = r["messages"]; s = next((m["content"] for m in ms if m["role"] == "system"), "")
    u = next((m["content"] for m in ms if m["role"] == "user"), None); a = ms[-1]["content"]
    if not u or u.strip()[:200] in used: continue
    mm = re.search(r"(\[\s*\{.*\}\s*\])", s, re.S); cm = re.match(r"\s*<tool_call>\s*(\[.*\])\s*</tool_call>\s*$", a, re.S)
    try: tools = json.loads(mm.group(1)); calls = json.loads(cm.group(1))
    except Exception: continue
    add("apigen", [sysmsg(tools), {"role": "user", "content": u}], dict(calls=[{"name": c["name"], "arguments": c.get("arguments", {})} for c in calls])); k += 1

# ---- programmatic, new seed
for _ in range(400):
    c = rnd.choice(CITIES); add("weather", [{"role": "system", "content": system_prompt(tool_set(["get_weather"], rnd), rnd)},
                                            {"role": "user", "content": rnd.choice(["Is it cold in {c} today?", "weather {c}?", "Should I bring an umbrella in {c}?", "What's it like in {c} right now?"]).format(c=c)}],
                                dict(calls=[{"name": "get_weather", "arguments": {"city": c}}]))
for _ in range(300):
    f, t, kk = rnd.choice(UNITS); v = rnd.randint(2, 400)
    add("units", [{"role": "system", "content": system_prompt(tool_set(["convert_units"], rnd), rnd)},
                  {"role": "user", "content": rnd.choice(["How much is {v} {fw} in {tw}?", "{v}{f} to {t}", "convert {v} {fw} into {tw} please"]).format(v=v, f=f, t=t, fw=UNIT_WORDS[f], tw=UNIT_WORDS[t])}],
        dict(calls=[{"name": "convert_units", "arguments": {"value": v, "from_unit": f, "to_unit": t}}]))
for _ in range(200):
    c = rnd.choice(CITIES); add("time", [{"role": "system", "content": system_prompt(tool_set(["get_time"], rnd), rnd)},
                                         {"role": "user", "content": rnd.choice(["What's the time in {c}?", "is it night in {c} now", "time {c}"]).format(c=c)}],
                             dict(calls=[{"name": "get_time", "arguments": {"city": c}}]))

# ---- no tool needed
S = glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data")[0]
mg = [r["messages"] for r in rows(f"{S}/smol-magpie-ultra/train-00005-*.parquet") if r["category"] in ("advice-seeking", "creative-writing", "brainstorming", "information-seeking", "role-playing")]
for ms in rnd.sample(mg, 1200):
    u = next(m["content"] for m in ms if m["role"] == "user")
    if len(u) > 1200: continue
    add("notool", [{"role": "system", "content": system_prompt(tool_set([], rnd), rnd)}, {"role": "user", "content": u}], dict(no_call=True))

# ---- RAG and memory (gen_rag_mem_pro generators, new seed)
conv, _ = G.build("train", 777, dict(squad=1200, hotpot=600, pubmed=0, sciq=500))
for kind, ms in conv:
    fu = next(i for i, x in enumerate(ms) if x["role"] == "user"); ref = ms[fu + 1]["content"]
    cite = re.findall(r"\[(\d+)\]", ref); ans = re.sub(r"\s*(\[\d+\])+\s*$", "", ref).rstrip(".")
    add(kind, ms[:fu + 1], dict(answerable=bool(cite), answer=ans, cite=cite))
pairs = G.short_pairs(); rr = random.Random(9090)
for _ in range(800):
    ms, facts = G.mem_conv(rr, pairs); lu = max(i for i, x in enumerate(ms) if x["role"] == "user"); ref = ms[lu + 1]["content"]
    vals = [v for _, v in facts if v and v in ref] or (["vegetarian"] if "vegetarian" in ref.lower() else [])
    if vals: add("mem", ms[:lu + 1], dict(values=vals))

with open(OUT, "w") as f:
    for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
from collections import Counter
print("PREF_PROMPTS", len(out), dict(Counter(x["kind"] for x in out)), flush=True)
