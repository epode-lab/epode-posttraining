"""tools_common.py (2026-12-09): tool-use format shared by the v2 data builder and the tool evaluation of the Saga English chat finetune.

Format (text only, so a LoRA on the existing chat template can learn it; no new special tokens):
  system message  : a short instruction + the available tools, one JSON object per line
  assistant call  : the whole assistant turn is exactly  <tool_call>{"name": ..., "arguments": {...}}</tool_call>
  tool result     : a system message  <tool_result>...</tool_result>
  assistant reply : plain, direct text for the user (no tool tags)
A conversation may contain several calls before the reply, and later user turns may or may not need another call."""
import ast, json, math, operator, random, re

TOOL_SPECS = {
    "calculator": {"name": "calculator", "description": "Evaluate an arithmetic expression exactly.",
                   "parameters": {"expression": "string, e.g. \"(48 + 24) / 3\""}},
    "search": {"name": "search", "description": "Search an encyclopedia and return the most relevant passages.",
               "parameters": {"query": "string"}},
    "get_weather": {"name": "get_weather", "description": "Current weather for a city.",
                    "parameters": {"city": "string", "unit": "\"celsius\" or \"fahrenheit\" (optional)"}},
    "convert_units": {"name": "convert_units", "description": "Convert a quantity between units.",
                      "parameters": {"value": "number", "from_unit": "string", "to_unit": "string"}},
    "get_time": {"name": "get_time", "description": "Current local date and time in a city.",
                 "parameters": {"city": "string"}},
    "send_email": {"name": "send_email", "description": "Send an email on the user's behalf.",
                   "parameters": {"to": "string", "subject": "string", "body": "string"}},
    "create_reminder": {"name": "create_reminder", "description": "Create a reminder at a given time.",
                        "parameters": {"text": "string", "time": "string"}},
}
INTROS = ["You are a helpful assistant with access to tools.",
          "You are a friendly assistant. You can use tools when they help.",
          "You help people with questions and tasks, and you can call tools.",
          "You are a concise assistant that can use tools."]
RULE = ("To use a tool, reply with only <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. "
        "Tool results come back as <tool_result>...</tool_result>. Use a tool only when it is needed; otherwise answer directly.")


def system_prompt(tools, rnd):
    lines = [rnd.choice(INTROS), RULE, "Tools:"] + [json.dumps(TOOL_SPECS[t]) for t in tools]
    return "\n".join(lines)


def tool_set(needed, rnd, k_min=2, k_max=5):
    """the needed tools (may be empty) plus random distractors, shuffled"""
    pool = [t for t in TOOL_SPECS if t not in needed]
    k = max(len(needed), rnd.randint(k_min, k_max))
    ts = list(needed) + rnd.sample(pool, max(0, k - len(needed)))
    rnd.shuffle(ts); return ts


def call(name, **args):
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"


def result(text):
    return "<tool_result>" + str(text) + "</tool_result>"


CALL_RE = re.compile(r"^\s*<tool_call>(\{.*\})</tool_call>\s*$", re.S)


def parse_call(reply):
    """-> (name, args) if the whole reply is one well-formed call, else None"""
    m = CALL_RE.match(reply or "")
    if not m: return None
    try:
        d = json.loads(m.group(1)); return d["name"], dict(d.get("arguments", {}))
    except Exception:
        return None


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr):
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)

    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100: raise ValueError("exponent too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval"))


def fmt_num(x):
    if isinstance(x, float):
        if math.isfinite(x) and abs(x - round(x)) < 1e-9: return str(int(round(x)))
        return ("%.6f" % x).rstrip("0").rstrip(".")
    return str(x)


# ---- synthetic world for weather / units / time (deterministic per seed) ----
CITIES = ["London", "Paris", "Tokyo", "New York", "Sydney", "Cairo", "Toronto", "Berlin", "Madrid", "Rome", "", "Mumbai", "Seoul",
          "Mexico City", "Cape Town", "Lisbon", "Oslo", "Chicago", "San Francisco", "Singapore", "Bangkok", "Istanbul", "Nairobi", "Lima",
          "Vienna", "Dublin", "Edinburgh", "Manchester", "Birmingham", "Boston", "Seattle", "Denver", "Athens", "Prague", "Warsaw", "Hanoi"]
CONDS = ["clear", "sunny", "partly cloudy", "overcast", "light rain", "heavy rain", "thunderstorms", "snow", "fog", "windy"]
UNITS = [("km", "mi", 0.621371), ("mi", "km", 1.609344), ("kg", "lb", 2.204623), ("lb", "kg", 0.453592), ("m", "ft", 3.28084),
         ("ft", "m", 0.3048), ("l", "gal", 0.264172), ("gal", "l", 3.785412), ("cm", "in", 0.393701), ("in", "cm", 2.54)]
UNIT_WORDS = {"km": "kilometres", "mi": "miles", "kg": "kilograms", "lb": "pounds", "m": "metres", "ft": "feet", "l": "litres",
              "gal": "gallons", "cm": "centimetres", "in": "inches"}


def weather_obs(city, rnd):
    c = rnd.randint(-8, 38); return {"city": city, "temp_c": c, "temp_f": round(c * 9 / 5 + 32), "condition": rnd.choice(CONDS),
                                     "humidity": rnd.randint(25, 95), "wind_kph": rnd.randint(0, 45)}
