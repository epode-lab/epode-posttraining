#!/usr/bin/env python3
"""gen_deepseek.py TASK N OUT_JSONL [MODEL] (A40, 2026-12-09): teacher data from the DeepSeek API for the Saga English chat finetune (v3).
The key is read from /root/.epode_secrets/deepseek_key (root-only file) and never printed. Resumable: existing ids in OUT are skipped.
TASK
  tools  : one realistic tool-use conversation per item. A random set of 2-6 tools (OpenAI-style JSON schemas, drawn from TOOL_POOL,
           names/descriptions sometimes paraphrased) and a scenario type (single call, multi-step chain, parallel calls, tool error ->
           recover, missing info -> one clarifying question, no tool needed, tools cannot help, multi-turn follow-up). The teacher writes the
           whole conversation incl. tool results; the assistant must call tools exactly in our format and answer directly.
  direct : the ideal reply to a real user prompt (magpie / oasst2 / systemchats prompts): direct, human, concise, no boilerplate;
           sometimes a 2-3 turn continuation with natural follow-ups.
  mathtool: a GSM8K / MetaMathQA word problem solved with calculator calls for every non-trivial arithmetic step, short final answer.
Output lines: {"id", "task", "messages": [...], "usage": {...}} in our message format (roles user / assistant / system; tool calls and
results as in tools_common.py)."""
import concurrent.futures as cf, glob, json, os, random, re, sys, threading, time, urllib.request
import pyarrow.parquet as pq
sys.path.insert(0, "/opt/tmp/chat_en")
from tools_common import CALL_RE, parse_call

TASK, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
MODEL = sys.argv[4] if len(sys.argv) > 4 else "deepseek-v4-pro"
KEY = open("/root/.epode_secrets/deepseek_key").read().strip()
H = "/opt/hf_home/hub"; WORKERS = int(os.environ.get("WORKERS", "32"))
lock = threading.Lock()

STYLE = ("Style for every assistant message meant for the user: answer directly and get to the point; sound like a knowledgeable "
         "person, not a template; no preamble (\"Sure!\", \"Great question\", \"Certainly\"), no closing offers (\"Let me know if...\", "
         "\"I hope this helps\"), no restating the question, never mention being an AI unless asked; markdown, headings or bullet lists only "
         "when they genuinely help; keep it as short as the request allows; vary sentence structure naturally.")


def api(messages, max_tokens=8000, temperature=1.0, tries=6):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                       "response_format": {"type": "json_object"}}).encode()
    for t in range(tries):
        try:
            req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                         headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=300))
            return r["choices"][0]["message"]["content"], r.get("usage", {})
        except Exception as e:
            time.sleep(min(60, 3 * 2 ** t) + random.random())
    return None, {}


# ---------------------------------------------------------------- tool pool (OpenAI-style function schemas)
def fn(name, desc, props, req):
    return {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}


S = lambda d: {"type": "string", "description": d}
NUM = lambda d: {"type": "number", "description": d}
INT = lambda d: {"type": "integer", "description": d}
BOOL = lambda d: {"type": "boolean", "description": d}
ENUM = lambda d, v: {"type": "string", "enum": v, "description": d}
TOOL_POOL = [
    fn("calculator", "Evaluate an arithmetic expression exactly.", {"expression": S("e.g. (48 + 24) / 3")}, ["expression"]),
    fn("search", "Search the web and return short result snippets.", {"query": S("search query")}, ["query"]),
    fn("wiki_lookup", "Return the summary of an encyclopedia article.", {"title": S("article title")}, ["title"]),
    fn("get_weather", "Current weather for a location.", {"location": S("city"), "unit": ENUM("temperature unit", ["celsius", "fahrenheit"])}, ["location"]),
    fn("get_forecast", "Daily weather forecast.", {"location": S("city"), "days": INT("1-7")}, ["location", "days"]),
    fn("convert_units", "Convert a quantity between units.", {"value": NUM("amount"), "from_unit": S("unit"), "to_unit": S("unit")}, ["value", "from_unit", "to_unit"]),
    fn("convert_currency", "Convert money between currencies at today's rate.", {"amount": NUM("amount"), "from": S("ISO code"), "to": S("ISO code")}, ["amount", "from", "to"]),
    fn("get_time", "Current local time in a city or time zone.", {"location": S("city or IANA zone")}, ["location"]),
    fn("date_diff", "Days between two dates.", {"start": S("YYYY-MM-DD"), "end": S("YYYY-MM-DD")}, ["start", "end"]),
    fn("create_event", "Add an event to the user's calendar.", {"title": S("title"), "start": S("ISO datetime"), "duration_min": INT("minutes"), "attendees": {"type": "array", "items": {"type": "string"}}}, ["title", "start"]),
    fn("list_events", "List calendar events in a date range.", {"from": S("ISO date"), "to": S("ISO date")}, ["from", "to"]),
    fn("send_email", "Send an email.", {"to": S("address"), "subject": S("subject"), "body": S("body")}, ["to", "subject", "body"]),
    fn("search_email", "Search the user's mailbox.", {"query": S("query"), "limit": INT("max results")}, ["query"]),
    fn("send_message", "Send a chat message to a contact.", {"contact": S("name"), "text": S("message")}, ["contact", "text"]),
    fn("find_contact", "Look up a contact's details.", {"name": S("name")}, ["name"]),
    fn("create_reminder", "Create a reminder.", {"text": S("what"), "time": S("when, natural language or ISO")}, ["text", "time"]),
    fn("set_timer", "Start a countdown timer.", {"minutes": NUM("duration in minutes"), "label": S("optional label")}, ["minutes"]),
    fn("add_todo", "Add an item to a to-do list.", {"item": S("task"), "list": S("list name")}, ["item"]),
    fn("get_directions", "Route and travel time between two places.", {"origin": S("start"), "destination": S("end"), "mode": ENUM("travel mode", ["driving", "walking", "transit", "cycling"])}, ["origin", "destination"]),
    fn("find_places", "Find nearby places such as restaurants or pharmacies.", {"query": S("what"), "near": S("location"), "open_now": BOOL("only open places")}, ["query", "near"]),
    fn("search_flights", "Search flights.", {"from": S("airport/city"), "to": S("airport/city"), "date": S("YYYY-MM-DD"), "passengers": INT("count")}, ["from", "to", "date"]),
    fn("book_flight", "Book a flight by its offer id.", {"offer_id": S("id from search_flights"), "passenger_name": S("full name")}, ["offer_id", "passenger_name"]),
    fn("search_hotels", "Search hotels.", {"city": S("city"), "check_in": S("date"), "check_out": S("date"), "max_price": NUM("per night")}, ["city", "check_in", "check_out"]),
    fn("get_stock_price", "Latest price of a stock.", {"ticker": S("symbol")}, ["ticker"]),
    fn("get_news", "Latest news headlines on a topic.", {"topic": S("topic"), "count": INT("number of headlines")}, ["topic"]),
    fn("translate", "Translate text.", {"text": S("text"), "target_language": S("language")}, ["text", "target_language"]),
    fn("define_word", "Dictionary definition of a word.", {"word": S("word")}, ["word"]),
    fn("get_recipe", "Find a recipe.", {"dish": S("dish"), "diet": S("optional dietary restriction")}, ["dish"]),
    fn("nutrition_info", "Nutrition facts for a food.", {"food": S("food"), "grams": NUM("portion in grams")}, ["food"]),
    fn("play_music", "Play music on the user's speaker.", {"query": S("song, artist or playlist")}, ["query"]),
    fn("smart_home", "Control a smart-home device.", {"device": S("device name"), "action": S("on/off/set"), "value": S("optional value, e.g. 21C")}, ["device", "action"]),
    fn("get_order_status", "Status of an online order.", {"order_id": S("order number")}, ["order_id"]),
    fn("track_package", "Tracking info for a parcel.", {"tracking_number": S("number")}, ["tracking_number"]),
    fn("run_python", "Run a short Python snippet and return stdout.", {"code": S("python code")}, ["code"]),
    fn("sql_query", "Run a read-only SQL query on the company database.", {"query": S("SQL")}, ["query"]),
    fn("read_file", "Read a text file from the user's workspace.", {"path": S("path")}, ["path"]),
    fn("write_note", "Save a note.", {"title": S("title"), "content": S("content")}, ["title", "content"]),
    fn("get_exchange_rate", "Exchange rate between two currencies.", {"base": S("ISO code"), "quote": S("ISO code")}, ["base", "quote"]),
    fn("check_availability", "Check a restaurant's table availability.", {"restaurant": S("name"), "date": S("date"), "time": S("time"), "party_size": INT("people")}, ["restaurant", "date", "time", "party_size"]),
    fn("make_reservation", "Book a restaurant table.", {"restaurant": S("name"), "date": S("date"), "time": S("time"), "party_size": INT("people"), "name": S("booking name")}, ["restaurant", "date", "time", "party_size", "name"]),
    fn("get_sports_score", "Latest score or result of a team.", {"team": S("team")}, ["team"]),
    fn("movie_showtimes", "Cinema showtimes for a film.", {"movie": S("title"), "city": S("city"), "date": S("date")}, ["movie", "city"]),
    fn("get_bank_balance", "Balance of one of the user's accounts.", {"account": ENUM("account", ["checking", "savings", "credit"])}, ["account"]),
    fn("transfer_money", "Transfer money between the user's own accounts.", {"from_account": S("account"), "to_account": S("account"), "amount": NUM("amount")}, ["from_account", "to_account", "amount"]),
    fn("air_quality", "Air quality index for a city.", {"city": S("city")}, ["city"]),
    fn("public_holidays", "Public holidays in a country for a year.", {"country": S("country"), "year": INT("year")}, ["country", "year"]),
    fn("unit_price", "Compare price per unit of products.", {"items": {"type": "array", "items": {"type": "object"}, "description": "list of {name, price, quantity, unit}"}}, ["items"]),
    fn("geocode", "Coordinates of an address.", {"address": S("address")}, ["address"]),
]
SCEN = [("single call", 22), ("multi-step chain: the second call needs the first call's result", 14), ("parallel: two or three independent calls in one assistant turn (several <tool_call> lines)", 7),
        ("arithmetic inside an everyday request: the numbers must go through the calculator, never computed in the head", 12),
        ("the tool returns an error or empty result; the assistant recovers sensibly (retry with corrected arguments, another tool, or tells the user plainly)", 7),
        ("an important argument is missing or ambiguous: the assistant asks ONE short clarifying question, the user answers, then the call happens", 9),
        ("no tool is needed (chit-chat, opinion, general knowledge, writing): answer directly with no call even though tools are listed", 14),
        ("the request cannot be done with the available tools: say so briefly and help as far as possible without inventing tool results", 5),
        ("multi-turn: 2-4 user turns where later turns refer back (pronouns, 'and tomorrow?', 'make it 3 people'), some turns need tools, some do not", 10)]
DOMAINS = ["travel", "cooking", "personal finance", "work emails", "fitness", "home", "shopping", "studying", "small business", "parenting",
           "commuting", "weekend plans", "health admin", "data at work", "family logistics", "hobbies", "pets", "moving house", "events", "sports"]
PERSONAS = ["a busy nurse", "a university student", "a retired teacher", "a software engineer", "a small café owner", "a parent of two",
            "a freelance designer", "a sales manager", "a teenager", "a non-native English speaker who writes tersely", "a project manager",
            "someone in a hurry who types in lowercase", "a researcher", "a traveller abroad", "a shop assistant"]
FMT = ("Conversation format (JSON object with key \"messages\", a list of {\"role\", \"content\"}): roles are \"user\", \"assistant\" and "
       "\"tool\". An assistant turn that calls tools contains ONLY one or more lines of exactly <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> "
       "(valid JSON, argument names and types exactly as in the schema, no extra text). Each call is followed by one \"tool\" message whose content "
       "is the tool's raw output (realistic JSON or text, consistent and plausible; you play the tool). The final assistant turn for each user "
       "request is plain text for the user, using the tool outputs faithfully, never inventing data a tool did not return. Use real-looking "
       "names, places, dates in 2026 and numbers.")


def tools_item(rnd):
    k = rnd.randint(2, 6); tools = rnd.sample(TOOL_POOL, k)
    if rnd.random() < 0.35 and not any(t["name"] == "calculator" for t in tools): tools.append(TOOL_POOL[0])
    sc = rnd.choices([s for s, _ in SCEN], [w for _, w in SCEN])[0]
    dom, per = rnd.choice(DOMAINS), rnd.choice(PERSONAS)
    prompt = (f"Write one realistic conversation between a user ({per}, topic: {dom}) and an assistant that has these tools:\n"
              + "\n".join(json.dumps(t) for t in tools) + f"\n\nScenario: {sc}.\n{FMT}\n{STYLE}\n"
              "The user writes naturally (typos and brevity allowed), never mentions tool names. Return only the JSON object.")
    return prompt, tools, sc


def direct_item(rnd, pool):
    src, msgs = rnd.choice(pool)
    sysm = next((m["content"] for m in msgs if m["role"] == "system"), None)
    first = next(m["content"] for m in msgs if m["role"] == "user")
    multi = rnd.random() < 0.35
    prompt = ((f"System prompt the assistant must follow: {sysm}\n" if sysm else "") +
              f"User message:\n<<<\n{first}\n>>>\n\nWrite the ideal assistant reply. {STYLE}\n" +
              ("Then continue the conversation with 1-2 more natural user follow-ups (they may refer back to earlier turns) and the ideal replies.\n" if multi else "") +
              "Return a JSON object {\"messages\": [{\"role\": \"user\"|\"assistant\", \"content\": ...}, ...]} starting with the user message above "
              "verbatim.")
    return prompt, sysm, src


def math_item(rnd, pool):
    q = rnd.choice(pool)
    prompt = (f"Problem from a user:\n<<<\n{q}\n>>>\n\nThe assistant has one tool: " + json.dumps(TOOL_POOL[0]) + "\n" + FMT +
              "\nEvery arithmetic operation beyond trivial single-digit facts must go through the calculator (one or more calls, possibly several "
              "expressions in sequence). The final reply states the answer in one or two plain sentences with a very brief justification, "
              f"no step-by-step essay. {STYLE}\nReturn only the JSON object.")
    return prompt, q


ROLEMAP = {"user": "user", "assistant": "assistant", "tool": "system"}


def convert(msgs, sysm=None, tools=None):
    """teacher JSON -> our message list; tool outputs become <tool_result> system messages; validates call format and tool names"""
    from tools_common import system_prompt
    out = []
    if tools is not None:
        names = {t["name"] for t in tools}
        intro = random.choice(["You are a helpful assistant with access to tools.", "You are a concise assistant that can call tools.",
                               "You help people get things done. You can use tools."])
        rule = ("To use tools, reply with only <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> lines. Tool results come back as "
                "<tool_result>...</tool_result>. Use a tool only when it is needed; otherwise answer directly.")
        out.append({"role": "system", "content": "\n".join([intro, rule, "Tools:"] + [json.dumps(t) for t in tools])})
    elif sysm:
        out.append({"role": "system", "content": sysm})
    for m in msgs:
        r = ROLEMAP.get(m.get("role")); c = m.get("content")
        if r is None or not isinstance(c, str) or not c.strip(): return "bad_role_or_empty"
        if m["role"] == "tool": c = "<tool_result>" + c.strip() + "</tool_result>"
        if r == "assistant" and "<tool_call>" in c:
            lines = [l for l in c.strip().split("\n") if l.strip()]
            for l in lines:
                pc = parse_call(l)
                if pc is None: return "call_format"
                if tools is not None and pc[0] not in names: return "unknown_tool"
        out.append({"role": r, "content": c.strip()})
    if not out or out[-1]["role"] != "assistant" or "<tool_call>" in out[-1]["content"]: return "no_final_reply"
    return out


def main():
    rnd = random.Random(hash((TASK, OUT)) & 0xffffffff)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    pool = []
    if TASK == "direct":
        S_ = glob.glob(f"{H}/datasets--HuggingFaceTB--smoltalk/snapshots/*/data")[0]
        for sub in ("smol-magpie-ultra", "systemchats-30k", "everyday-conversations"):
            for f in sorted(glob.glob(f"{S_}/{sub}/train-*.parquet"))[:2]:
                for r in pq.read_table(f).to_pylist():
                    if sub == "smol-magpie-ultra" and (r.get("category") in ("coding", "math") or r.get("quality") not in ("good", "excellent")): continue
                    pool.append((sub, r["messages"]))
        O = pq.read_table(glob.glob(f"{H}/datasets--OpenAssistant--oasst2/snapshots/*/data/train-*.parquet")[0]).to_pylist()
        pool += [("oasst2", [{"role": "user", "content": r["text"]}]) for r in O if r["parent_id"] is None and r["lang"] == "en" and not r["deleted"]]
    if TASK == "mathtool":
        G = pq.read_table(glob.glob(f"{H}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]).to_pylist()
        pool = [r["question"] for r in G]
    items = []
    for i in range(N):
        iid = f"{TASK}-{i}"
        if iid in done: continue
        if TASK == "tools": p, tools, sc = tools_item(rnd); items.append((iid, p, dict(tools=tools, scen=sc)))
        elif TASK == "direct": p, sysm, src = direct_item(rnd, pool); items.append((iid, p, dict(sysm=sysm, src=src)))
        elif TASK == "mathtool": p, q = math_item(rnd, pool); items.append((iid, p, dict(tools=[TOOL_POOL[0]])))
    stats = dict(ok=0, bad=0, ptok=0, ctok=0); t0 = time.time()

    def work(it):
        iid, p, meta = it
        txt, us = api([{"role": "user", "content": p}])
        rec = None; why = "api_fail" if not txt else "json"
        if txt:
            try:
                msgs = json.loads(txt)["messages"]
                conv = convert(msgs, meta.get("sysm"), meta.get("tools"))
                if isinstance(conv, str): why = conv; conv = None
                if conv: rec = dict(id=iid, task=TASK, meta={k: v for k, v in meta.items() if k != "tools"}, messages=conv, usage=us)
            except Exception:
                rec = None
        with lock:
            stats["ptok"] += us.get("prompt_tokens", 0); stats["ctok"] += us.get("completion_tokens", 0)
            if rec:
                stats["ok"] += 1
                with open(OUT, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                stats["bad"] += 1; stats.setdefault("why", {}); stats["why"][why] = stats["why"].get(why, 0) + 1
            n = stats["ok"] + stats["bad"]
            if n % 50 == 0: print(f"{n}/{len(items)} ok {stats['ok']} bad {stats['bad']} tokens in {stats['ptok']} out {stats['ctok']} {time.time()-t0:.0f}s", flush=True)

    with cf.ThreadPoolExecutor(WORKERS) as ex: list(ex.map(work, items))
    print("DONE", TASK, json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
