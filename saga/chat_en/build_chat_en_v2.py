#!/usr/bin/env python3
"""build_chat_en_v2.py OUT_JSON [HELDOUT_JSON] (A40, 2026-12-09): v2 English SFT set for the Saga-7B-Instruct LoRA. Goals:
understand intent, choose the right tool (arithmetic goes to a calculator, facts to search, actions to action tools), answer directly
without filler / repetition / robotic templates, multi-turn, follow instructions. Losing some knowledge or maths is acceptable.

Tool data is synthesised from local datasets in the tools_common.py format (no downloads):
  calc_gsm8k   GSM8K train: every <<expr=value>> annotation becomes one calculator call + result, then the plain solution as the reply
  calc_direct  random arithmetic questions -> one calculator call -> a one-line answer
  search_squad SQuAD v2 train: 1-3 questions on one passage; the first triggers search, follow-ups are answered from the same result
               without a new call; unanswerable questions get an honest "it doesn't say"
  search_hotpot HotpotQA train (distractor): search returns the 2 gold paragraphs + 1 distractor, short answer
  weather / units / time / email / reminder: programmatic, varied phrasings; some requests lack a needed detail -> ask one question
  notool       ordinary chat with a tool list in the system prompt: answered directly, no call
Chat (no tools): everyday-conversations, oasst2 English, systemchats-30k, smol-magpie-ultra (good/excellent, no coding/maths), rewrite,
summarize; replies with assistant boilerplate ("As an AI", "I hope this helps", "Great question", ...) or heavy markdown are dropped,
every reply <= 1,200 chars. IF: tulu-3 personas IF, smol-constraints. Small replay: MBPP, plain GSM8K.
The held-out file (optional 2nd argument) gets tool tasks built the same way from the VALIDATION / TEST splits for the tool eval."""
import ast, glob, json, random, re, sys
import pyarrow.parquet as pq
from tokenizers import Tokenizer
sys.path.insert(0, "/opt/tmp/chat_en")
from tools_common import *

OUT = sys.argv[1]; HELD = sys.argv[2] if len(sys.argv) > 2 else None
MAXTOK, CAP = 2048, 1200
H = "/opt/hf_home/hub"
tok = Tokenizer.from_file("/opt/flag_eval/ckpt/saga_instruct_mix07/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, END, ROLE = 0, 9, {"user": 4, "assistant": 5, "system": 6}
NL = enc("\n")
rnd = random.Random(20261209)
BOILER = re.compile(r"(?i)\b(as an ai|an ai (language )?model|i'?m an ai|language model|i hope this helps|great question|"
                    r"i'?d be (happy|glad) to|feel free to|let me know if you|in conclusion|delve|it'?s important to note|"
                    r"certainly!|absolutely!|of course!|happy to help)\b")


def render(msgs):
    ids, mask = [EOT], [0]
    for m in msgs:
        body = [ROLE[m["role"]]] + enc("\n" + m["content"].strip()); tr = 1 if m["role"] == "assistant" else 0
        ids += body + [END] + NL; mask += [0] + [tr] * (len(body) - 1) + [tr] + [0] * len(NL)
    return ids, mask


def clean_ok(msgs, cap=CAP):
    if not msgs or msgs[-1]["role"] != "assistant": return False
    for m in msgs:
        if m["role"] not in ROLE or not m["content"].strip(): return False
        if m["role"] == "assistant":
            c = m["content"]
            if len(c) > cap or BOILER.search(c): return False
            if c.count("**") > 8 or len(re.findall(r"(?m)^#{1,4} ", c)) > 1 or len(re.findall(r"(?m)^\s*[-*\d]+[.)]? ", c)) > 8: return False
    return True


def rows(pattern):
    out = []
    for f in sorted(glob.glob(pattern)): out += pq.read_table(f).to_pylist()
    return out


def pick(xs, n):
    xs = list(xs); rnd.shuffle(xs); return xs[:n]


data = []   # (kind, messages)
S = glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data")[0]
# ---------------- chat ----------------
ev = [r["messages"] for r in rows(f"{S}/everyday-conversations/train-*.parquet") if clean_ok(r["messages"])]
O = rows(glob.glob(f"{H}/datasets--OpenAssistant--oasst2/snapshots/*/data")[0] + "/train-*.parquet")
good = lambda r: r["lang"] == "en" and not r["deleted"] and r["review_result"] and not r["synthetic"]
kids = {}
for r in O:
    if good(r) and r["parent_id"]: kids.setdefault(r["parent_id"], []).append(r)
oa = []
for root in O:
    if root["parent_id"] or not good(root) or root["role"] != "prompter": continue
    msgs, cur = [{"role": "user", "content": root["text"]}], root
    for _ in range(3):
        a = sorted([k for k in kids.get(cur["message_id"], []) if k["role"] == "assistant" and k["rank"] is not None], key=lambda k: k["rank"])
        if not a: break
        msgs.append({"role": "assistant", "content": a[0]["text"]}); cur = a[0]
        p = [k for k in kids.get(cur["message_id"], []) if k["role"] == "prompter"]
        if not p: break
        msgs.append({"role": "user", "content": p[0]["text"]}); cur = p[0]
    while msgs and msgs[-1]["role"] != "assistant": msgs.pop()
    if clean_ok(msgs): oa.append(msgs)
sc = [r["messages"] for r in rows(f"{S}/systemchats-30k/train-*.parquet") if clean_ok(r["messages"])]
mg = [r["messages"] for r in rows(f"{S}/smol-magpie-ultra/train-*.parquet")
      if r["quality"] in ("good", "excellent") and r["category"] not in ("coding", "math") and clean_ok(r["messages"])]
rw = [r["messages"] for r in rows(f"{S}/smol-rewrite/train-*.parquet") if clean_ok(r["messages"])]
sm = [r["messages"] for r in rows(f"{S}/smol-summarize/train-*.parquet") if clean_ok(r["messages"])]
cons = [r["messages"] for r in rows(f"{S}/smol-constraints/train-*.parquet") if clean_ok(r["messages"], 1600)]
tl = [r["messages"] for r in rows(f"{H}/datasets--allenai--tulu-3-sft-personas-instruction-following/snapshots/*/data/*.parquet") if clean_ok(r["messages"], 1600)]
print("pools: everyday", len(ev), "oasst2", len(oa), "systemchats", len(sc), "magpie", len(mg), "rewrite", len(rw), "summarize", len(sm),
      "constraints", len(cons), "tulu_if", len(tl), flush=True)
ev = pick(ev, len(ev)); oa = pick(oa, len(oa)); mg = pick(mg, len(mg))
NOTOOL_N = 3000; nt_src = ev[:800] + oa[:1000] + mg[:1200]; ev, oa, mg = ev[800:], oa[1000:], mg[1200:]
data += [("everyday", m) for m in ev] + [("oasst2", m) for m in oa] + [("systemchats", m) for m in pick(sc, 3000)]
data += [("magpie", m) for m in mg[:5000]] + [("rewrite", m) for m in pick(rw, 800)] + [("summarize", m) for m in pick(sm, 800)]
data += [("constraints", m) for m in pick(cons, 2000)] + [("tulu_if", m) for m in pick(tl, 5000)]
for m in nt_src[:NOTOOL_N]:   # no-tool chat with a tool list in the system prompt
    m = [x for x in m if x["role"] != "system"]
    data.append(("notool", [{"role": "system", "content": system_prompt(tool_set([], rnd), rnd)}] + m))

# ---------------- tools ----------------
ANN = re.compile(r"<<([^=<>]+)=([^<>]+)>>")


def gsm_tool(r):
    sol, ans = r["answer"].split("####"); calls = ANN.findall(sol)
    if not calls: return None
    msgs = [{"role": "system", "content": system_prompt(tool_set(["calculator"], rnd), rnd)}, {"role": "user", "content": r["question"]}]
    for e, v in calls:
        try: got = fmt_num(safe_eval(e))
        except Exception: return None
        msgs += [{"role": "assistant", "content": call("calculator", expression=e.strip())}, {"role": "system", "content": result(got)}]
    reply = re.sub(r"<<[^>]*>>", "", sol).strip()
    return msgs + [{"role": "assistant", "content": reply}]


def gsm_plain(r):
    sol, ans = r["answer"].split("####")
    return [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": re.sub(r"<<[^>]*>>", "", sol).strip() + f"\nThe answer is {ans.strip()}."}]


CALC_Q = ["What's {e}?", "Can you work out {e}?", "{e} = ?", "Quick one: {e}", "How much is {e}?", "Calculate {e} for me.", "what is {e}",
          "I need {e}, please.", "Compute {e}."]
CALC_A = ["{v}", "It's {v}.", "{e} = {v}", "That comes to {v}.", "{v}."]


def calc_direct():
    a, b, c = rnd.randint(12, 99999), rnd.randint(2, 9999), rnd.randint(2, 99)
    e = rnd.choice([f"{a} * {b}", f"{a} / {c}", f"{a} + {b} - {c}", f"({a} - {b}) * {c}", f"{b}^2", f"{c}% of {a}"])
    v = fmt_num(safe_eval(e.replace(" of ", " * ")))
    q = rnd.choice(CALC_Q).format(e=e)
    return [{"role": "system", "content": system_prompt(tool_set(["calculator"], rnd), rnd)}, {"role": "user", "content": q},
            {"role": "assistant", "content": call("calculator", expression=e.replace(" of ", " * "))}, {"role": "system", "content": result(v)},
            {"role": "assistant", "content": rnd.choice(CALC_A).format(e=e, v=v)}]


NOT_SAY = ["The passage I found doesn't say.", "I couldn't find that in the search results.", "The source doesn't mention that.",
           "I don't have that from what I found."]


def nice_span(s):
    s = s.strip(); return (s[0].upper() + s[1:] if s else s) + ("" if s.endswith((".", "!", "?")) else ".")


def squad_convs(rs, n):
    by = {}
    for r in rs: by.setdefault(r["context"], []).append(r)
    ctxs = pick(list(by.items()), n); out = []
    for ctx, qs in ctxs:
        qs = pick(qs, rnd.randint(1, 3)); title = qs[0]["title"].replace("_", " ")
        msgs = [{"role": "system", "content": system_prompt(tool_set(["search"], rnd), rnd)}]
        for i, q in enumerate(qs):
            msgs.append({"role": "user", "content": q["question"].strip()})
            if i == 0:
                msgs += [{"role": "assistant", "content": call("search", query=q["question"].strip().rstrip("?").strip())},
                         {"role": "system", "content": result(f"{title}: {ctx}")}]
            a = q["answers"]["text"]
            msgs.append({"role": "assistant", "content": nice_span(a[0]) if a else rnd.choice(NOT_SAY)})
        out.append(msgs)
    return out


def hotpot_conv(r):
    c = ast.literal_eval(r["context"]) if isinstance(r["context"], str) else r["context"]
    sf = ast.literal_eval(r["supporting_facts"]) if isinstance(r["supporting_facts"], str) else r["supporting_facts"]
    titles, sents = list(c["title"]), list(c["sentences"])
    gold = [i for i, t in enumerate(titles) if t in set(sf["title"])]; other = [i for i in range(len(titles)) if i not in gold]
    if len(gold) < 2 or not other: return None
    sel = gold[:2] + [rnd.choice(other)]; rnd.shuffle(sel)
    res = "\n".join(f"{titles[i]}: {''.join(sents[i]).strip()}" for i in sel)
    a = r["answer"].strip(); a = {"yes": "Yes.", "no": "No."}.get(a.lower(), nice_span(a))
    return [{"role": "system", "content": system_prompt(tool_set(["search"], rnd), rnd)}, {"role": "user", "content": r["question"]},
            {"role": "assistant", "content": call("search", query=r["question"].strip().rstrip("?").strip())}, {"role": "system", "content": result(res)},
            {"role": "assistant", "content": a}]


W_Q = ["What's the weather like in {c}?", "Is it raining in {c} right now?", "how hot is it in {c}", "Do I need a jacket in {c} today?",
       "Weather in {c}?", "What's it like outside in {c} at the moment?", "Give me the current temperature in {c}{f}.",
       "I'm flying to {c} tonight, what's the weather there?"]
W_A = ["It's {t} and {cond} in {c}.", "{c} is at {t} right now, {cond}.", "Currently {t} in {c} with {cond} and {h}% humidity.",
       "{cond_cap} in {c}, about {t}. Wind {w} km/h.", "Right now it's {t} in {c} — {cond}."]


def weather_conv():
    c = rnd.choice(CITIES); fah = rnd.random() < 0.3; o = weather_obs(c, rnd)
    t = f"{o['temp_f']}°F" if fah else f"{o['temp_c']}°C"
    q = rnd.choice(W_Q).format(c=c, f=" in Fahrenheit" if fah else "")
    args = {"city": c, "unit": "fahrenheit"} if fah else {"city": c}
    a = rnd.choice(W_A).format(t=t, c=c, cond=o["condition"], cond_cap=o["condition"].capitalize(), h=o["humidity"], w=o["wind_kph"])
    if "jacket" in q: a += " " + ("Yes, take one." if o["temp_c"] < 14 or "rain" in o["condition"] else "You probably won't need one.")
    if "raining" in q: a = ("Yes, " if "rain" in o["condition"] or "thunder" in o["condition"] else "No, ") + a[0].lower() + a[1:]
    return [{"role": "system", "content": system_prompt(tool_set(["get_weather"], rnd), rnd)}, {"role": "user", "content": q},
            {"role": "assistant", "content": call("get_weather", **args)}, {"role": "system", "content": result(json.dumps(o))},
            {"role": "assistant", "content": a}]


U_Q = ["How many {tw} is {v} {fw}?", "Convert {v} {f} to {t}.", "{v} {f} in {t}?", "what's {v} {fw} in {tw}", "I ran {v} {fw}. How far is that in {tw}?"]


def units_conv():
    f, t, k = rnd.choice(UNITS); v = rnd.choice([rnd.randint(1, 500), round(rnd.uniform(0.5, 120), 1)]); out = round(v * k, 2)
    q = rnd.choice(U_Q).format(v=v, f=f, t=t, fw=UNIT_WORDS[f], tw=UNIT_WORDS[t])
    a = rnd.choice(["{v} {fw} is about {o} {tw}.", "About {o} {tw}.", "That's roughly {o} {tw}.", "{o} {tw}."]).format(
        v=v, fw=UNIT_WORDS[f], tw=UNIT_WORDS[t], o=fmt_num(out))
    return [{"role": "system", "content": system_prompt(tool_set(["convert_units"], rnd), rnd)}, {"role": "user", "content": q},
            {"role": "assistant", "content": call("convert_units", value=v, from_unit=f, to_unit=t)},
            {"role": "system", "content": result(json.dumps({"value": out, "unit": t}))}, {"role": "assistant", "content": a}]


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def time_conv():
    c = rnd.choice(CITIES); hh, mm = rnd.randint(0, 23), rnd.randint(0, 59); d = rnd.choice(DAYS)
    q = rnd.choice(["What time is it in {c}?", "Is it still morning in {c}?", "What day is it in {c} right now?", "time in {c}?",
                    "Can I call my friend in {c} now or is it too late?"]).format(c=c)
    hm = f"{hh:02d}:{mm:02d}"
    if "morning" in q: a = ("Yes, " if hh < 12 else "No, ") + f"it's {hm} in {c}."
    elif "day" in q: a = f"It's {d} in {c}, {hm}."
    elif "call" in q: a = f"It's {hm} there. " + ("That's late — maybe wait until morning." if hh >= 22 or hh < 7 else "That should be fine.")
    else: a = rnd.choice([f"It's {hm} in {c}.", f"{hm} ({d}) in {c}.", f"{hm} there."])
    return [{"role": "system", "content": system_prompt(tool_set(["get_time"], rnd), rnd)}, {"role": "user", "content": q},
            {"role": "assistant", "content": call("get_time", city=c)},
            {"role": "system", "content": result(json.dumps({"city": c, "local_time": hm, "weekday": d}))}, {"role": "assistant", "content": a}]


PEOPLE = ["Sam", "Priya", "Tom", "Alex", "Maria", "Chen", "Olivia", "Ben", "Fatima", "Jack"]
TASKS = ["call mum", "take the bins out", "book the dentist", "pay the electricity bill", "water the plants", "send the report",
         "pick up the kids", "renew my passport", "buy milk", "stretch"]
TIMES = ["6pm", "tomorrow at 9am", "in 20 minutes", "Friday at noon", "tonight at 8", "Monday morning"]


def action_conv():
    if rnd.random() < 0.5:
        task, when = rnd.choice(TASKS), rnd.choice(TIMES)
        q = rnd.choice(["Remind me to {t} {w}.", "can you remind me to {t} {w}", "Set a reminder: {t}, {w}."]).format(t=task, w=when)
        if rnd.random() < 0.2:   # missing time -> ask one short question, then act
            q2 = rnd.choice(["Remind me to {t}.", "I need a reminder to {t}."]).format(t=task)
            return [{"role": "system", "content": system_prompt(tool_set(["create_reminder"], rnd), rnd)}, {"role": "user", "content": q2},
                    {"role": "assistant", "content": rnd.choice(["Sure — when?", "What time should I remind you?", "When do you want the reminder?"])},
                    {"role": "user", "content": when}, {"role": "assistant", "content": call("create_reminder", text=task, time=when)},
                    {"role": "system", "content": result('{"status": "ok"}')}, {"role": "assistant", "content": rnd.choice(["Done.", f"Set for {when}.", f"Okay, I'll remind you {when}."])}]
        return [{"role": "system", "content": system_prompt(tool_set(["create_reminder"], rnd), rnd)}, {"role": "user", "content": q},
                {"role": "assistant", "content": call("create_reminder", text=task, time=when)}, {"role": "system", "content": result('{"status": "ok"}')},
                {"role": "assistant", "content": rnd.choice(["Done — reminder set for {w}.", "Okay, I'll remind you {w}.", "Set."]).format(w=when)}]
    p = rnd.choice(PEOPLE); addr = p.lower() + "@example.com"
    subj, body = rnd.choice([("Running late", "Hi {p}, I'm running about 15 minutes late. Sorry!"), ("Thanks", "Hi {p}, thanks again for your help today."),
                             ("Meeting tomorrow", "Hi {p}, are we still on for tomorrow at 10?"), ("Dinner", "Hi {p}, fancy dinner on Saturday?")])
    body = body.format(p=p)
    q = rnd.choice(["Email {p} ({a}) to say: {b}", "Send {a} an email titled \"{s}\" saying {b}", "Can you email {p} at {a}? Subject {s}. Message: {b}"]).format(
        p=p, a=addr, s=subj, b=body)
    return [{"role": "system", "content": system_prompt(tool_set(["send_email"], rnd), rnd)}, {"role": "user", "content": q},
            {"role": "assistant", "content": call("send_email", to=addr, subject=subj, body=body)}, {"role": "system", "content": result('{"status": "sent"}')},
            {"role": "assistant", "content": rnd.choice(["Sent.", f"Done, emailed {p}.", f"Email sent to {p}."])}]


def build_tools(gsm_rows, squad_rows, hot_rows, n):
    out = []
    out += [("calc_gsm8k", m) for m in (gsm_tool(r) for r in pick(gsm_rows, n["gsm"])) if m]
    out += [("calc_direct", calc_direct()) for _ in range(n["calc"])]
    out += [("search_squad", m) for m in squad_convs(squad_rows, n["squad"])]
    out += [("search_hotpot", m) for m in (hotpot_conv(r) for r in pick(hot_rows, n["hotpot"])) if m]
    out += [("weather", weather_conv()) for _ in range(n["weather"])] + [("units", units_conv()) for _ in range(n["units"])]
    out += [("time", time_conv()) for _ in range(n["time"])] + [("action", action_conv()) for _ in range(n["action"])]
    return out


G = rows(f"{H}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")
SQ = rows(f"{H}/datasets--rajpurkar--squad_v2/snapshots/*/squad_v2/train-*.parquet")
HP = rows(f"{H}/datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/train-*.parquet")
data += build_tools(G[:6500], SQ, HP, dict(gsm=5000, calc=1200, squad=4000, hotpot=3000, weather=1200, units=900, time=700, action=1200))
data += [("gsm8k_plain", gsm_plain(r)) for r in pick(G[6500:], 900)]
for sp in ("train", "validation", "prompt"):
    for r in rows(f"{H}/datasets--google-research-datasets--mbpp/snapshots/*/full/{sp}-*.parquet"):
        q = r["text"] + "\nYour code should pass these tests:\n" + "\n".join(r["test_list"])
        data.append(("mbpp", [{"role": "user", "content": q}, {"role": "assistant", "content": r["code"].replace("\r\n", "\n")}]))

OUTL, stats = [], {}
for k, m in data:
    ids, mask = render(m)
    if len(ids) > MAXTOK or sum(mask) == 0: continue
    stats.setdefault(k, [0, 0]); stats[k][0] += 1; stats[k][1] += len(ids); OUTL.append(dict(kind=k, ids=ids, mask=mask))
rnd.shuffle(OUTL); json.dump(OUTL, open(OUT, "w"))
tot = sum(v[1] for v in stats.values())
for k, (n, t) in sorted(stats.items(), key=lambda x: -x[1][1]): print(f"{k:16s} n={n:6d} tokens={t/1e6:6.2f}M ({100*t/tot:4.1f}%)")
print("TOTAL", len(OUTL), "conversations", round(tot / 1e6, 2), "M tokens", flush=True)
json.dump([dict(kind=k, messages=m) for k, m in rnd.sample(data, 40)], open(OUT.replace(".json", "_samples.json"), "w"), indent=1, ensure_ascii=False)

if HELD:   # held-out tool tasks from validation / test splits (different rows, same generators, different seed)
    rnd.seed(777)
    GT = rows(f"{H}/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")
    SV = rows(f"{H}/datasets--rajpurkar--squad_v2/snapshots/*/squad_v2/validation-*.parquet")
    HV = rows(f"{H}/datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")
    held = build_tools(GT, SV, HV, dict(gsm=300, calc=100, squad=200, hotpot=200, weather=100, units=100, time=60, action=100))
    nt = [m for m in pick(rows(f"{S}/everyday-conversations/test-*.parquet"), 100)]
    held += [("notool", [{"role": "system", "content": system_prompt(tool_set([], rnd), rnd)}] + [x for x in r["messages"] if x["role"] != "system"][:1])
             for r in nt]
    json.dump([dict(kind=k, messages=m) for k, m in held], open(HELD, "w"), ensure_ascii=False)
    print("HELDOUT", len(held), {k: sum(1 for kk, _ in held if kk == k) for k in sorted({k for k, _ in held})}, flush=True)
