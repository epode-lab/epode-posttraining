#!/usr/bin/env python3
"""build_v3c.py OUT_JSON (A40, 2026-12-09): v3c SFT set = sft_v3.json with the general chat part replaced by self-distillation.
  - dropped: every GENERAL kind of gen_selfdistill.py and gsm8k_plain (third-party answers that pulled Saga-Instruct away from its own
    style: v3a IFEval 69.1 -> 47.0, GSM8K 69.3 -> 50.5, open-answer loops 8% -> 29.5%)
  - added: sd_all.jsonl (Saga-Instruct's own filtered replies, GSM8K only correct ones)
  - kept: tools / RAG / memory / professional / DeepSeek kinds, minus every conversation whose non-tool assistant text loops
    (same rule as the evals: a sentence of >= 12 chars twice or a 4-gram 4 times) - this drops most of pro_scienceqa / mbpp / hermes
    templated answers.
  - self-distilled replies are also dropped when they refuse a benign request (the base refuses ~5% of no_robots creative tasks,
    e.g. job-interview-style wedding vows), carry boilerplate with a curly apostrophe (the generator's filter missed "I\u2019d be happy
    to") or talk about the instruction ("the exact phrase ... should be included")."""
import collections, json, os, re, sys
from tokenizers import Tokenizer
OUT = sys.argv[1]
GENERAL = {"pub_no_robots", "tulu_if", "magpie", "notool", "systemchats", "constraints", "oasst2", "everyday", "rewrite", "summarize", "gsm8k_plain"}
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
NL = enc("\n"); ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}


def render(msgs):
    ids, mask = [EOT], [0]
    for m in msgs:
        body = [ROLE[m["role"]]] + enc("\n" + m["content"].strip()); tr = 1 if m["role"] == "assistant" else 0
        ids += body + [END] + NL; mask += [0] + [tr] * (len(body) - 1) + [tr] + [0] * len(NL)
    return ids, mask


def loops(t):
    w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    units = [u.strip() for u in re.split(r"[\n.!?]", t) if len(u.strip()) >= 12]
    return any(v >= 2 for v in collections.Counter(units).values()) or any(v >= 4 for v in collections.Counter(g).values())


BOILER = re.compile(r"(?i)\b(as an ai|language model|i hope this helps|great question|i'?d be (happy|glad) to|feel free to|let me know if you|certainly!|absolutely!)")
REFUSE = re.compile(r"(?i)(i'?m sorry, but i (can'?t|cannot)|i (can'?t|cannot) (assist|help) with|i'?m (not able|unable) to (assist|help|provide)|i won'?t be able to)")
META = re.compile(r"(?i)(the exact phrase .{0,40} (should be|is) included|as (requested|instructed), (i|the response)|this response (includes|contains|meets))")


def spans(x):
    out, cur = [], []
    for t, k in zip(x["ids"], x["mask"]):
        if k: cur.append(t)
        elif cur: out.append(cur); cur = []
    if cur: out.append(cur)
    return [tok.decode([t for t in s if t > 15]) for s in out]


D = json.load(open("/opt/tmp/chat_en/sft_v3.json")); out = []; st = collections.Counter()
for x in D:
    if x["kind"] in GENERAL: st["drop_general_" + x["kind"]] += 1; continue
    if any("<tool_call>" not in s and loops(s) for s in spans(x)): st["drop_loop_" + x["kind"]] += 1; continue
    out.append(x); st["keep_" + x["kind"]] += 1
for l in open(os.environ.get("SD", "/opt/tmp/chat_en/sd_all.jsonl")):   # run_v3c2.sh: SD = sd_check/sd_final.jsonl
    r = json.loads(l); a = r["messages"][-1]["content"].replace("\u2019", "'")
    bad = "refuse" if REFUSE.search(a) else "boiler" if BOILER.search(a) else "meta" if META.search(a) else None
    if bad: st[f"sd_drop_{bad}_{r['kind']}"] += 1; continue
    ids, mask = render(r["messages"])
    if len(ids) > 4096: st["sd_toolong"] += 1; continue
    out.append(dict(kind=r["kind"], ids=ids, mask=mask)); st["add_" + r["kind"]] += 1
json.dump(out, open(OUT, "w"))
tot = collections.defaultdict(lambda: [0, 0])
for x in out: tot[x["kind"]][0] += 1; tot[x["kind"]][1] += sum(x["mask"])
print(json.dumps(dict(st), indent=0))
print("V3C", len(out), "conversations,", sum(len(x["ids"]) for x in out), "tokens,", sum(v[1] for v in tot.values()), "supervised")
