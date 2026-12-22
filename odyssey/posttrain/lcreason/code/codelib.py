#!/usr/bin/env python3
"""codelib.py: building blocks of the generated projects: name pools, the Module container and randomised filler definitions.

Filler templates use @name@ (a random identifier / word, the same for the same key inside one template) and @i1:lo:hi@ (random integer,
repeated as @i1@). Every filler runs without error when it is imported and touches no state of any other module."""
import re

NOUNS = """invoice shipment parcel ledger voucher batch order quote refund tariff route depot carrier pallet manifest receipt coupon basket account
customer supplier warehouse ticket booking reading sensor meter alarm channel packet session token cursor buffer segment page index shard replica
snapshot bucket digest lease quota budget margin payroll roster shift course grade exam lesson recipe portion harvest orchard turbine boiler valve
pump circuit relay beacon probe transcript caption playlist track chapter footnote""".split()
VERBS = """apply adjust settle resolve merge collect convert estimate normalize prepare refresh reconcile register release rotate schedule select split
summarize tally trim update validate weigh allocate balance calibrate classify combine derive evaluate expand extract finalize gather inspect""".split()
ADJS = """active archived bulk cached chilled daily deferred domestic express external fragile frozen global heavy inbound insured internal late
light local manual monthly nightly northern outbound partial pending premium primary priority regional remote seasonal secondary shared southern
standard tracked transit urgent verified weekly""".split()
WORDS = """amber anchor birch cedar cobalt copper coral crane delta ember falcon garnet harbor hazel indigo iris jade juniper lotus maple marble
meadow nickel olive onyx opal orchid pearl pine quartz raven ridge river saffron sierra slate sparrow summit tundra velvet walnut willow zephyr""".split()
VARS = "amount value total count size level score units weight span rate offset limit width depth volume".split()
PKG_WORDS = """agora altair basalt brightway cartwheel cloudmill corvid dockyard driftwood eastgate farrow fernhill gearbox glasshouse greyfield
hearthstone ironbark kestrel lanternfish larkspur marlowe millbrook northwind oakline packhorse quillpen redwing saltmarsh silverline stonebridge
tidewater trailhead umberworks vineyard watermark westbrook windrose yarrow""".split()
PKG_TAILS = ["", "", "", "_core", "_next", "_legacy", "_ops", "_lab", "_app", "_tools"]
SUBDIRS = ["core", "services", "support", "engine", "shared", "domain", "adapters", "workflow"]          # never used as a module name
KEYWORDS = {"import", "global", "index", "track", "page"}


def camel(*words):
    return "".join(w.capitalize() for w in "_".join(words).split("_"))


def pick_name(rng, used, make, tries=200):
    for k in range(tries):
        n = make()
        if k > tries // 2: n += f"_{rng.randint(2, 99)}"
        if n not in used: used.add(n); return n
    raise RuntimeError("name pool exhausted")


class Module:
    """One source file: docstring, import lines, blocks (separated by two blank lines)."""
    def __init__(self, path, doc=""):
        self.path = path; self.doc = doc; self.imports = []; self.blocks = []; self.used = set(); self._text = None

    @property
    def name(self): return self.path[:-3].replace("/", ".")

    def imp(self, *lines):
        for s in lines:
            if s not in self.imports: self.imports.append(s)
        self._text = None

    def add(self, *blocks):
        self.blocks += [b.strip("\n") for b in blocks]; self._text = None

    def text(self):
        if self._text is None:
            std = sorted(s for s in self.imports if _is_std(s)); own = sorted(s for s in self.imports if not _is_std(s))
            head = "\n\n".join(x for x in ("\n".join(std), "\n".join(own)) if x)
            self._text = "\n\n\n".join(x for x in ([f'"""{self.doc}"""\n\n{head}'.strip("\n")] if self.doc else [head]) + self.blocks if x)
        return self._text

    def pad(self, rng, n):
        """Insert n filler definitions between the existing blocks."""
        for _ in range(n):
            imps, b = filler_block(rng, self.used); self.imp(*imps); self.blocks.insert(rng.randint(0, len(self.blocks)), b); self._text = None


STD = {"re", "math", "json", "dataclasses", "collections", "functools", "itertools", "typing", "enum", "statistics", "operator", "string", "datetime"}
def _is_std(line): return line.split()[1].split(".")[0] in STD


# ---------------------------------------------------------------- fillers
F_FUNCS = [
    ("", '''def @fn@(rows, key="@s1@"):
    """Group rows by one field, keeping the input order inside each group."""
    groups = {}
    for row in rows:
        groups.setdefault(row.get(key), []).append(row)
    return groups'''),
    ("import re", '''def @fn@(text):
    """Turn a free-form title into a short slug."""
    text = re.sub(r"[^a-z0-9]+", "-", text.lower())
    return text.strip("-")[:@i1:20:64@]'''),
    ("", '''def @fn@(items, size=@i1:5:60@):
    """Yield consecutive chunks of at most `size` items."""
    for start in range(0, len(items), size):
        yield items[start:start + size]'''),
    ("import math", '''def @fn@(@v1@, @v2@, step=@i1:2:12@):
    """Number of steps needed to cover the distance between two readings."""
    gap = abs(@v1@ - @v2@)
    return math.ceil(gap / step) if gap else 0'''),
    ("", '''def @fn@(record):
    """Return a list of problems found in a raw record (empty when it is fine)."""
    problems = []
    if not record.get("@s1@"):
        problems.append("missing @s1@")
    if record.get("@v1@", 0) > @i1:50:900@:
        problems.append("@v1@ is too large")
    if len(str(record.get("@s2@", ""))) > @i2:8:40@:
        problems.append("@s2@ is too long")
    return problems'''),
    ("", '''def @fn@(@v1@, low=@i1:0:9@, high=@i2:40:400@):
    """Clamp a number to the allowed interval."""
    if @v1@ < low:
        return low
    return high if @v1@ > high else @v1@'''),
    ("from collections import Counter", '''def @fn@(events, top=@i1:3:12@):
    """Most common event names together with how often they occur."""
    counts = Counter(event["name"] for event in events)
    return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:top]'''),
    ("", '''def @fn@(left, right):
    """Merge two mappings of lists without changing either of them."""
    merged = {key: list(values) for key, values in left.items()}
    for key, values in right.items():
        merged.setdefault(key, []).extend(v for v in values if v not in merged[key])
    return merged'''),
    ("from functools import lru_cache", '''@lru_cache(maxsize=@i1:32:512@)
def @fn@(n):
    """Cost of a @s1@ ladder with n rungs."""
    if n < 2:
        return n + @i2:1:9@
    return @fn@(n - 1) + @fn@(n - 2) - @i3:1:5@'''),
    ("import json", '''def @fn@(payload, indent=@i1:1:4@):
    """Stable text form of a payload, used in log lines and in cache keys."""
    body = {str(k): v for k, v in payload.items() if v is not None}
    return json.dumps(body, sort_keys=True, indent=indent)'''),
    ("", '''def @fn@(lines, marker="@s1@"):
    """Split a report into the part before the marker line and the part after it."""
    for i, line in enumerate(lines):
        if line.strip().lower() == marker:
            return lines[:i], lines[i + 1:]
    return lines, []'''),
    ("", '''def @fn@(@v1@, @v2@=@i1:2:40@, *, strict=False):
    """Share of the @s1@ line that is already used, in percent."""
    if @v2@ == 0:
        if strict:
            raise ZeroDivisionError("empty @s1@ line")
        return 0
    return round(100 * @v1@ / @v2@, @i2:1:3@)'''),
    ("", '''def @fn@(readings, window=@i1:2:9@):
    """Moving sum over the last `window` readings."""
    out, running = [], 0
    for i, reading in enumerate(readings):
        running += reading
        if i >= window:
            running -= readings[i - window]
        out.append(running)
    return out'''),
    ("", '''def @fn@(path, sep="/"):
    """Look up a nested key such as a/b/c and return a getter for it."""
    parts = [p for p in path.split(sep) if p]

    def getter(tree, default=None):
        for part in parts:
            if not isinstance(tree, dict) or part not in tree:
                return default
            tree = tree[part]
        return tree

    return getter'''),
    ("", '''def @fn@(names, taken=("@s1@", "@s2@")):
    """Give every name a numeric suffix when it is already taken."""
    seen, out = set(taken), []
    for name in names:
        candidate, n = name, 2
        while candidate in seen:
            candidate = f"{name}-{n}"
            n += 1
        seen.add(candidate)
        out.append(candidate)
    return out'''),
    ("from datetime import timedelta", '''def @fn@(day, holidays=()):
    """Next working day after `day`, skipping weekends and holidays."""
    day += timedelta(days=1)
    while day.weekday() >= 5 or day in holidays:
        day += timedelta(days=1)
    return day'''),
    ("import itertools", '''def @fn@(groups, limit=@i1:10:200@):
    """Flatten nested groups and stop after `limit` entries."""
    return list(itertools.islice(itertools.chain.from_iterable(groups), limit))'''),
    ("", '''def @fn@(table, width=@i1:8:24@):
    """Render a mapping as aligned text, one entry per line."""
    lines = []
    for key in sorted(table):
        lines.append(f"{key:<{width}} {table[key]!s:>@i2:6:14@}")
    return "\\n".join(lines)'''),
    ("", '''def @fn@(action, attempts=@i1:2:7@, ignore=(KeyError,)):
    """Call `action` until it works or the attempts are used up."""
    last = None
    for _ in range(attempts):
        try:
            return action()
        except ignore as error:
            last = error
    raise RuntimeError("@s1@ action kept failing") from last'''),
    ("import statistics", '''def @fn@(samples, spread=@i1:2:6@):
    """Drop samples that are far away from the median."""
    if len(samples) < 3:
        return list(samples)
    mid = statistics.median(samples)
    dev = statistics.median(abs(s - mid) for s in samples) or 1
    return [s for s in samples if abs(s - mid) <= spread * dev]'''),
    ("", '''def @fn@(entry):
    """Human-readable one-line description of an entry."""
    name = entry.get("name", "@s1@")
    state = "on" if entry.get("enabled", True) else "off"
    return f"{name} [{state}] @v1@={entry.get('@v1@', @i1:1:90@)}"'''),
    ("", '''def @fn@(pairs):
    """Topological order of (before, after) pairs; raises on a cycle."""
    after, waiting = {}, {}
    for a, b in pairs:
        after.setdefault(a, []).append(b)
        waiting[b] = waiting.get(b, 0) + 1
        waiting.setdefault(a, 0)
    ready = sorted(n for n, c in waiting.items() if c == 0)
    order = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for nxt in after.get(node, []):
            waiting[nxt] -= 1
            if waiting[nxt] == 0:
                ready.append(nxt)
    if len(order) != len(waiting):
        raise ValueError("cycle in @s1@ graph")
    return order'''),
]
F_CLASSES = [
    ("from dataclasses import dataclass, field", '''@dataclass
class @C1@:
    """One line of the @s1@ sheet."""
    name: str
    @v1@: int = @i1:1:99@
    @v2@: int = @i2:1:99@
    labels: list = field(default_factory=list)

    def total(self, extra=@i3:0:15@):
        return self.@v1@ * self.@v2@ + extra

    def tagged(self, label):
        return label in self.labels'''),
    ("", '''class @C1@:
    """Keeps the most recent entries and forgets the oldest ones."""

    def __init__(self, capacity=@i1:10:300@):
        self.capacity = capacity
        self._entries = {}

    def put(self, key, value):
        self._entries.pop(key, None)
        self._entries[key] = value
        while len(self._entries) > self.capacity:
            self._entries.pop(next(iter(self._entries)))

    def get(self, key, default=None):
        return self._entries.get(key, default)

    def __len__(self):
        return len(self._entries)'''),
    ("", '''class @C1@(ValueError):
    """Raised when a @s1@ record cannot be used."""

    def __init__(self, field, value):
        super().__init__(f"bad {field}: {value!r}")
        self.field = field
        self.value = value'''),
    ("from enum import Enum", '''class @C1@(Enum):
    @K1@ = @i1:1:9@
    @K2@ = @i2:10:19@
    @K3@ = @i3:20:29@

    @classmethod
    def parse(cls, text):
        """Accept a member name in any case."""
        return cls[text.strip().upper()]

    @property
    def final(self):
        return self is @C1@.@K3@'''),
    ("", '''class @C1@:
    """Small state machine for the life cycle of a @s1@ job."""
    TRANSITIONS = {
        "@s2@": ("@s3@", "@s4@"),
        "@s3@": ("@s4@",),
        "@s4@": (),
    }

    def __init__(self, state="@s2@"):
        self.state = state
        self.history = [state]

    def advance(self, target):
        if target not in self.TRANSITIONS[self.state]:
            raise ValueError(f"cannot go from {self.state} to {target}")
        self.state = target
        self.history.append(target)
        return self'''),
    ("", '''class @C1@:
    """Accumulates numbers and reports simple statistics about them."""

    def __init__(self, start=@i1:0:20@, scale=@i2:1:6@):
        self.scale = scale
        self.values = [start]

    def push(self, value):
        self.values.append(value * self.scale)
        return self

    def mean(self):
        return sum(self.values) / len(self.values)

    def spread(self):
        return max(self.values) - min(self.values)'''),
]
F_CONST = [
    ("", '''@K1@ = {
    "@s1@": @i1:2:99@,
    "@s2@": @i2:2:99@,
    "@s3@": @i3:2:99@,
    "@s4@": @i4:2:99@,
}'''),
    ("", '''@K1@ = [@i1:1:60@, @i2:1:60@, @i3:1:60@, @i4:1:60@, @i5:1:60@]
@K2@ = "@s1@-@s2@"'''),
    ("", '''@K1@ = @i1:10:900@
@K2@ = @i2:2:40@
@K3@ = ("@s1@", "@s2@", "@s3@")'''),
    ("", '''@K1@ = {
    "@s1@": {"@v1@": @i1:1:80@, "@v2@": @i2:1:80@, "enabled": True},
    "@s2@": {"@v1@": @i3:1:80@, "@v2@": @i4:1:80@, "enabled": False},
    "@s3@": {"@v1@": @i5:1:80@, "@v2@": @i6:1:80@, "enabled": True},
}'''),
]
_TOK = re.compile(r"@([A-Za-z]+\d*)(?::(\d+):(\d+))?@")


def fill(rng, template, used):
    """Replace the placeholders; names of functions, classes and constants are new inside `used`."""
    env = {}; free_words = rng.sample(WORDS, 12); free_vars = rng.sample(VARS, 6)

    def sub(m):
        key, lo, hi = m.groups()
        if key not in env:
            if lo is not None: env[key] = str(rng.randint(int(lo), int(hi)))
            elif key.startswith("fn"): env[key] = pick_name(rng, used, lambda: f"{rng.choice(VERBS)}_{rng.choice(NOUNS)}")
            elif key.startswith("C"): env[key] = pick_name(rng, used, lambda: camel(rng.choice(ADJS), rng.choice(NOUNS)))
            elif key.startswith("K"): env[key] = pick_name(rng, used, lambda: f"{rng.choice(ADJS)}_{rng.choice(NOUNS)}".upper())
            elif key.startswith("s"): env[key] = free_words.pop()
            else: env[key] = free_vars.pop()
        return env[key]
    return _TOK.sub(sub, template)


def filler_block(rng, used):
    group = rng.choices([F_FUNCS, F_CLASSES, F_CONST], [6, 2, 2])[0]
    imp, tpl = rng.choice(group)
    return ([imp] if imp else []), fill(rng, tpl, used)


DOCS = ["Helpers for the {a} {n} workflow.", "Everything related to {a} {n} records.", "{A} {n} utilities shared by several services.",
        "Internal tools for handling a {n}.", "Reporting code for {a} {n} data.", "Support code around the {n} model."]


def make_doc(rng):
    a = rng.choice(ADJS); return rng.choice(DOCS).format(a=a, A=a.capitalize(), n=rng.choice(NOUNS))


def filler_module(rng, path, blocks):
    m = Module(path, make_doc(rng)); m.pad(rng, blocks); return m
