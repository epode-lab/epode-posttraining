#!/usr/bin/env python3
"""build_v3.py OUT_JSON HELDOUT_JSON (A40, 2026-12-09): v3 SFT set = v2 (sft_en_v2.json, templated tool kinds halved) + free public data
(public_sft.jsonl from convert_public.py) + DeepSeek v4-pro teacher data
generated so far (ds/tools.jsonl, ds/direct.jsonl, ds/mathtool.jsonl). Every 30th DeepSeek tool conversation (by item number) is held out
as the ds_tools eval set (tool schemas / scenarios unseen in training). DeepSeek replies pass the same filters as v2 (assistant
boilerplate, heavy markdown; direct replies <= 1,600 chars). Rendering = the model's chat template; tool results are system messages."""
import json, re, sys
from tokenizers import Tokenizer
OUT, HELD = sys.argv[1:3]
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, END, ROLE = 0, 9, {"user": 4, "assistant": 5, "system": 6}
NL = enc("\n"); MAXTOK = 4096   # 12-09: RAG documents / long memory conversations
BOILER = re.compile(r"(?i)\b(as an ai|an ai (language )?model|language model|i hope this helps|great question|i'?d be (happy|glad) to|"
                    r"feel free to|let me know if you|in conclusion|delve|it'?s important to note|certainly!|absolutely!|happy to help)\b")


def render(msgs):
    ids, mask = [EOT], [0]
    for m in msgs:
        body = [ROLE[m["role"]]] + enc("\n" + m["content"].strip()); tr = 1 if m["role"] == "assistant" else 0
        ids += body + [END] + NL; mask += [0] + [tr] * (len(body) - 1) + [tr] + [0] * len(NL)
    return ids, mask


def ok(msgs, cap):
    for m in msgs:
        if m["role"] == "assistant" and "<tool_call>" not in m["content"]:
            c = m["content"]
            if len(c) > cap or BOILER.search(c): return False
            if c.count("**") > 8 or len(re.findall(r"(?m)^#{1,4} ", c)) > 1: return False
    return True


data = json.load(open("/opt/tmp/chat_en/sft_en_v2.json")); held = []; stats = {}
# v2's templated synthetic tool kinds are halved now that diverse public + teacher tool data exists
TEMPLATED = {"calc_direct", "weather", "units", "time", "action"}
data = [x for i, x in enumerate(data) if x["kind"] not in TEMPLATED or i % 2 == 0]
for l in list(open("/opt/tmp/chat_en/public_sft.jsonl")) + list(open("/opt/tmp/chat_en/extra_rmp.jsonl")):   # public data + RAG / memory / professional
    r = json.loads(l); ids, mask = render(r["messages"])
    if len(ids) > MAXTOK: stats["pub_toolong"] = stats.get("pub_toolong", 0) + 1; continue
    data.append(dict(kind=(r["kind"] if r["kind"].split("_")[0] in ("rag", "mem", "pro") else "pub_" + r["kind"]), ids=ids, mask=mask))
for k in ("tools", "direct", "mathtool"):
    try: lines = open(f"/opt/tmp/chat_en/ds/{k}.jsonl").read().splitlines()
    except FileNotFoundError: continue
    for l in lines:
        try: r = json.loads(l)
        except Exception: continue
        n = int(r["id"].split("-")[1]); kind = "ds_" + k
        if k == "tools" and n % 30 == 0: held.append(dict(kind="ds_tools", messages=r["messages"], scen=r["meta"].get("scen"))); continue
        if not ok(r["messages"], 1600 if k == "direct" else 1200): stats[kind + "_filtered"] = stats.get(kind + "_filtered", 0) + 1; continue
        ids, mask = render(r["messages"])
        if len(ids) > MAXTOK: stats[kind + "_toolong"] = stats.get(kind + "_toolong", 0) + 1; continue
        data.append(dict(kind=kind, ids=ids, mask=mask)); stats[kind] = stats.get(kind, 0) + 1
json.dump(data, open(OUT, "w")); json.dump(held, open(HELD, "w"), ensure_ascii=False)
tot = {}
for x in data: tot.setdefault(x["kind"], [0, 0]); tot[x["kind"]][0] += 1; tot[x["kind"]][1] += len(x["ids"])
T = sum(v[1] for v in tot.values())
for k, (n, t) in sorted(tot.items(), key=lambda x: -x[1][1]): print(f"{k:16s} n={n:6d} tokens={t/1e6:6.2f}M ({100*t/T:4.1f}%)")
print("TOTAL", len(data), round(T / 1e6, 2), "M tokens | heldout ds_tools", len(held), "| filtered", stats, flush=True)
