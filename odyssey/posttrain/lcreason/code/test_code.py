#!/usr/bin/env python3
"""test_code.py: tests of the long-context code generators. One process, standard library, well under a minute.
run: nice -n 19 python3 test_code.py [--per_family 50]"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common
import gen_code_trace as G
import gen_repo_tasks as R
import sandbox
import verify

PASS, FAIL = [], []


def ok(name, cond, info=""):
    (PASS if cond else FAIL).append(name); print(f"[{'ok' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info != "" else ""), flush=True)


def context_of(inst):
    """(context text, question text) of a prompt, for both question positions."""
    p = inst["prompt"]; a = re.search(common.HEADER_RE[inst["meta"]["style"]], p, re.M).start()
    marks = ("\n\nNow answer the question", "\n\n现在请回答") if inst["meta"]["question_pos"] == "start" else ("\n\nQuestion: ", "\n\n问题：")
    b = max(p.rfind(m) for m in marks); return p[a:b], p[:a] + p[b:]


def shown_files(inst):
    """The project exactly as the model sees it: parsed back from the prompt text."""
    return [(f["path"], f["text"]) for f in common.split_dump(context_of(inst)[0], common.HEADER_RE[inst["meta"]["style"]])]


# ---------------------------------------------------------------- heuristics that must not work
def cheats(inst):
    """{name: answer} of strategies that do not understand the code."""
    ctx, q = context_of(inst); nums = re.findall(r"(?<![\w.])-?\d+(?![\w.])", ctx); ids = re.findall(r"[A-Za-z_]\w{3,}", ctx)
    defs = re.findall(r"\b(?:def|class) (\w+)", ctx); last_words = [x for x in re.findall(r"`([^`]+)`", q) if "." in x]
    common_n = collections.Counter(nums).most_common(1); common_i = collections.Counter(ids).most_common(1); common_d = collections.Counter(defs).most_common(1)
    return {"last number": nums[-1], "first number": nums[0], "most frequent number": common_n[0][0], "most frequent identifier": common_i[0][0], "most frequent definition": common_d[0][0],
            "last definition": defs[-1], "first definition": defs[0], "number in the question": (re.findall(r"\d+", " ".join(last_words)) or ["none"])[0], "name in the question": last_words[0].split("(")[0].split(".")[-1] if last_words else "none"}


def variants(gold, kind):
    """Correct replies in different formats."""
    v = [f"Answer: {gold}", f"**Answer:** `{gold}`", f"答案：{gold}", f"最终答案：{gold}\n\n推导：\n- a.py 返回 7", f"Let me trace the calls.\nstep 1 gives 5\n\nFinal answer: {gold}", f"Answer:\n```\n{gold}\n```",
         f"Answer: {gold}\n\nDerivation:\n- `f(x=3)` in a/b.py returns 12", f"  answer:   {gold}  ", gold]
    if kind != "line": v += [f"Answer: {gold}.", f"答案：{gold}。"]
    if kind in ("value", "name", "path"): v += [f'Answer: "{gold}"', f"Answer: {gold} (see a/b.py)"]
    if kind == "set": items = gold.split(", ")[::-1]; v += ["Answer: " + ", ".join(items), "Answer: [" + ", ".join(f'"{x}"' for x in items) + "]", "答案：" + "、".join(f"`{x}`" for x in items), "Answer:\n" + "\n".join("- " + x for x in items)]
    if kind == "name": v += [f"Answer: `{gold}()`"]
    return v


def near_misses(gold, kind):
    v = [f"Answer: {gold}x", f"Answer: x{gold}", f"Answer: {gold}\nAnswer: something else", "Answer:", "", f"The code is long but {gold} appears in it."]
    if re.fullmatch(r"-?\d+", gold): v += [f"Answer: {int(gold) + 1}", f"Answer: {gold}0", f"Answer: {gold}.5", f"Answer: {gold} or {int(gold) + 1}", f"Answer: -{gold}"]
    elif kind in ("value", "name"): v += [f"Answer: {gold[:-1]}", f"Answer: {gold.swapcase()}"]
    if kind == "set": items = gold.split(", "); v += ["Answer: " + ", ".join(items[:-1]), "Answer: " + ", ".join(items + ["extra_one"])]
    if kind == "path": v += ["Answer: " + gold.split("/")[-1], "Answer: other/" + gold] if "/" in gold else []
    if kind == "signature": v += ["Answer: " + re.sub(r"\((\w+)", r"(other_\1", gold, 1), "Answer: " + gold.split("(")[0]]
    return v


def verifier_tests(insts, label):
    bad_a = [(i["id"], v) for i in insts for v in variants(i["gold"], verify.comparison(i["task"], i["gold"], i["meta"])) if not verify.check(v, i["gold"], i["task"], i["meta"])]
    bad_r = [(i["id"], v) for i in insts for v in near_misses(i["gold"], verify.comparison(i["task"], i["gold"], i["meta"])) if verify.check(v, i["gold"], i["task"], i["meta"])]
    ok(f"{label}: verifier accepts correct replies in many formats", not bad_a, bad_a[:2] or len(insts)); ok(f"{label}: verifier rejects near-misses", not bad_r, bad_r[:2] or len(insts))
    rows = [common.to_chat_row(i, m) for i in insts for m in ("none", "after", "before")]
    ok(f"{label}: the assistant text of every chat row passes the verifier", all(verify.check(r["messages"][1]["content"], r["meta"]["gold"], r["task"]) for r in rows), len(rows))


def cheat_table(insts, label, limit):
    hit = collections.Counter(); per = collections.defaultdict(collections.Counter); tot = collections.Counter(i["task"] for i in insts)
    for i in insts:
        for k, a in cheats(i).items():
            if verify.check("Answer: " + a, i["gold"], i["task"], i["meta"]): hit[k] += 1; per[k][i["task"]] += 1
    rate = {k: round(100 * hit[k] / len(insts), 1) for k in cheats(insts[0])}; worst = max(((per[k][t] / tot[t], k, t) for k in per for t in per[k]), default=(0, "", ""))
    ok(f"{label}: shortcut heuristics score below {limit} %", max(rate.values()) < limit, rate); print("     worst heuristic on a single task:", f"{100 * worst[0]:.1f} %", *worst[1:])


# ---------------------------------------------------------------- code trace
def test_trace(per_family):
    t0 = time.time(); insts, stats = [], {}; count = common.estimate_tokens
    for fi, fam in enumerate(G.FAMILIES):
        for s in range(per_family):
            i = G.generate(1000 * fi + s, fam, hops=2 + s % 4, entities=8 + s % 6, target=[4000, 6000, 9000][s % 3], lang=["en", "zh"][s % 2], count=count, stats=stats, question_pos=["end", "end", "start"][s % 3])
            if i: insts.append(i)
    ok("trace: an instance is found for every seed", len(insts) == per_family * len(G.FAMILIES), f"{len(insts)} instances, {time.time() - t0:.1f} s, attempts {stats}")
    bad = []
    for i in insts:                                    # what is executed here is the text inside the prompt, not the generator's own files
        r = sandbox.run(shown_files(i), dict(i["meta"]["query"]), both=True)
        if not r["ok"] or r["value"] != i["gold"]: bad.append((i["id"], r))
    ok("trace: executing the project parsed back from the prompt reproduces the gold (2 hash seeds)", not bad, bad[:1] or len(insts))
    fresh = [i for i in insts if i["id"].endswith(("7", "3"))][:24]; bad = [i["id"] for i in fresh if sandbox.run_fresh(shown_files(i), i["meta"]["query"]).get("value") != i["gold"]]
    ok("trace: a new isolated interpreter gives the same answer", not bad, bad or len(fresh))
    err = [abs(i["meta"]["tokens"] / i["meta"]["target_tokens"] - 1) for i in insts]; ok("trace: length within 10 % of the target", max(err) < 0.10, f"max {100 * max(err):.1f} %, mean {100 * sum(err) / len(err):.1f} %")
    rel = [e["rel"] for i in insts for e in i["meta"]["evidence"]]; dec = [sum(1 for x in rel if int(10 * x) == d) / len(rel) for d in range(10)]
    ok("trace: evidence covers all tenths of the context", min(dec) > 0.05 and max(dec) < 0.17, " ".join(f"{100 * d:.0f}%" for d in dec))
    sp = [i["meta"]["evidence"][-1]["rel"] - i["meta"]["evidence"][0]["rel"] for i in insts]; ok("trace: evidence of an instance spans the context", sum(sp) / len(sp) > 0.55, f"mean span {sum(sp) / len(sp):.2f}, share below 0.3: {sum(x < 0.3 for x in sp) / len(sp):.2f}")
    ok("trace: evidence offsets point at code of the named file", all(i["prompt"][e["start"]:e["end"]] in dict(shown_files(i))[e["path"]] for i in insts for e in i["meta"]["evidence"]))
    ok("trace: at least two pieces of evidence are necessary (mutation test)", all(i["meta"]["hops_effective"] >= 2 for i in insts), f"mean {sum(i['meta']['hops_effective'] for i in insts) / len(insts):.1f}")
    verifier_tests(insts, "trace"); cheat_table(insts, "trace", 3.0)
    golds = collections.Counter(i["gold"] for i in insts); ok("trace: no answer dominates", golds.most_common(1)[0][1] <= max(3, 0.02 * len(insts)), golds.most_common(2))
    ok("trace: prompts are distinct", len({i["prompt"] for i in insts}) == len(insts))
    return insts


def test_determinism():
    code = "import sys,hashlib,json; sys.dont_write_bytecode=True; sys.path.insert(0,%r)\nimport gen_code_trace as G, sandbox\nh=hashlib.sha1()\nfor k,f in enumerate(G.FAMILIES): h.update(json.dumps(G.generate(77+k,f,hops=4,target=6000)).encode())\nsandbox.close_servers(); print(h.hexdigest())" % HERE
    out = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=s)).stdout.strip() for s in ("1", "2")]
    ok("same seed gives the same instances in processes with different hash seeds", out[0] and out[0] == out[1], out[0][:12])
    r = common.SPLITS; ok("seed ranges of train / dev / test are disjoint", r["train"][1] <= r["dev"][0] and r["dev"][1] <= r["test"][0])
    try: common.instance_seed("train", 999_999_999, 5); hit = False
    except ValueError: hit = True
    ok("a seed outside its split is refused", hit)


def test_long():
    t0 = time.time(); out = [G.generate(5000 + k, f, hops=h, entities=20, target=t, lang="en") for k, (f, h, t) in enumerate([("call_chain", 8, 32000), ("registry_aggregate", 8, 64000), ("config_layers", 8, 128000)])]
    ok("long instances (32K / 64K / 128K, 8 hops)", all(i and abs(i["meta"]["tokens"] / i["meta"]["target_tokens"] - 1) < 0.1 for i in out), f"{time.time() - t0:.1f} s, " + ", ".join(f"{i['meta']['tokens']} tokens {i['meta']['n_files']} files" for i in out if i))
    i = G.generate(5100, "call_chain", hops=4, target=None, ratio=0.7); ok("distractor ratio knob", i and abs(i["meta"]["distractor_ratio"] - 0.7) < 0.08, i and i["meta"]["distractor_ratio"])
    pad = G._pad_files([dict(id="r", files=[dict(path=f"lib/m{k}.py", text=f"# real file {k}\n" + "x = 1\n" * 100) for k in range(30)])]); i = G.generate(5101, "which_raises", hops=3, target=12000, pad=pad, pad_frac=0.4)
    ok("real files as padding", i and "vendor/r0000/lib/m" in i["prompt"])


def test_guards():
    q = lambda e: dict(setup=["import m"], expr=e, mode="eval")
    ok("sandbox: infinite loop is stopped", not sandbox.run([("m.py", "def f():\n    while True:\n        pass")], q("m.f()"), timeout=1)["ok"])
    ok("sandbox: hash-order dependent answer is rejected", sandbox.run([("m.py", "def f():\n    return ''.join({c * 3 for c in 'abcdefghijklmnop'})")], q("m.f()")).get("error") == "non-deterministic")
    ok("sandbox: network and file writing are blocked", all("forbidden" in sandbox.run([("m.py", s)], q("m.f()")).get("error", "") for s in ("import socket\ndef f():\n    return socket.socket()", "def f():\n    return open('x', 'w')")))


# ---------------------------------------------------------------- repository tasks
REPO = {
    "shop/__init__.py": "from .pricing import net_price\n",
    "shop/pricing.py": '"""Prices."""\nfrom shop.taxes import tax_for\n\nBASE = 3\n\n\ndef net_price(item, qty: int = 1, *, rebate=None) -> int:\n    """Price of qty items."""\n    cost = item["cost"] * qty\n    return cost - (rebate or 0) + tax_for(cost, item["zone"])\n\n\ndef list_price(item):\n    return item["cost"] + BASE\n',
    "shop/taxes.py": 'import yaml\n\nRATES = {"a": 5, "b": 9}\n\n\ndef tax_for(amount, zone, floor=0):\n    return max(floor, amount * RATES[zone] // 100)\n\n\ndef load_rates(path):\n    with open(path) as fh:\n        return yaml.safe_load(fh)\n',
    "shop/cart.py": 'from . import taxes\nfrom .pricing import net_price, list_price\n\n\nclass Cart:\n    def __init__(self, zone):\n        self.zone = zone\n        self.items = []\n\n    def put(self, item):\n        self.items.append(item)\n\n    def grand_total(self):\n        return sum(net_price(i) for i in self.items)\n\n    def shipping_tax(self, fee):\n        extra = len(self.items)\n        fee = fee + extra\n        return taxes.tax_for(fee, self.zone)\n',
    "shop/report.py": 'import yaml\nfrom shop import net_price\nfrom shop.cart import Cart\n\n\ndef monthly_summary(items, zone):\n    """Summary text."""\n    cart = Cart(zone)\n    for item in items:\n        cart.put(item)\n    return yaml.dump({"total": cart.grand_total(), "one": net_price(items[0])})\n',
    "shop/json.py": "def encode_basket(basket, indent=2):\n    return str(basket)\n",
    "tools/export.py": 'import json\nfrom shop.pricing import list_price as lp\nfrom shop.report import monthly_summary\n\n\ndef export_all(rows, zone):\n    data = [lp(r) for r in rows]\n    return json.dumps(data) + monthly_summary(rows, zone)\n\n\ndef export_one(row, zone):\n    return monthly_summary([row], zone)\n',
    "tools/hooks.py": 'from shop.taxes import load_rates\n\nHOOKS = [load_rates]\n\n\ndef helper_step(value):\n    return value\n\n\ndef run_hooks(p):\n    return [h(p) for h in HOOKS], load_rates(p)\n',
    "tests/helpers.py": "def helper_step(value):\n    return value + 1\n", "tests/broken.py": "def broken_thing(:\n    pass\n", "README.md": "# Shop\nUse net_price to get a price.\n",
}


def test_repo():
    files = [(p, t.strip("\n")) for p, t in REPO.items()]; ix = R.RepoIndex(files); names = lambda n: None if ix.callers(n) is None else {(p, q) for p, q, _ in ix.callers(n)}
    ok("repo: file that does not parse is skipped", "tests/broken.py" in ix.bad and "tests/broken.py" not in ix.info)
    ok("repo: unique definition", ix.unique_def("tax_for")[0] == "shop/taxes.py" and ix.unique_def("helper_step") is None and ix.unique_def("broken_thing") is None)
    ok("repo: callers through module alias, relative import and re-export", names("tax_for") == {("shop/pricing.py", "net_price"), ("shop/cart.py", "Cart.shipping_tax")} and names("net_price") == {("shop/cart.py", "Cart.grand_total"), ("shop/report.py", "monthly_summary")}, names("net_price"))
    ok("repo: callers across folders", names("monthly_summary") == {("tools/export.py", "export_all"), ("tools/export.py", "export_one")})
    ok("repo: aliased or passed-around functions are dropped", names("list_price") is None and names("load_rates") is None)
    ok("repo: importers of a module", set(ix.importers("shop/taxes.py")) == {"shop/pricing.py", "shop/cart.py", "tools/hooks.py"} and set(ix.importers("shop/pricing.py")) == {"shop/__init__.py", "shop/cart.py", "tools/export.py"})
    ok("repo: `import json` beside shop/json.py is treated as unclear", ix.importers("shop/json.py") is None); ok("repo: importers of an external package", set(ix.external_importers("yaml")) == {"shop/taxes.py", "shop/report.py"})
    repo = dict(id="tiny/shop", files=[dict(path=p, text=t) for p, t in REPO.items()]); insts = [i for t in R.TASKS for s in range(12) for i in [R.generate(s, repo, t, 8000, ["en", "zh"][s % 2], common.estimate_tokens)] if i]
    n = collections.Counter(i["task"] for i in insts); ok("repo: every task kind is produced", set(n) == set(R.TASKS), dict(n))
    sig = {i["gold"] for i in insts if i["task"] == "repo_signature"}; ok("repo: signatures", "net_price(item, qty: int=1, *, rebate=None) -> int" in sig, len(sig)); nl = [i for i in insts if i["task"] == "repo_next_line"]
    ok("repo: next line is a true line of the file and does not occur in the prompt", all(i["gold"] not in i["prompt"] and any(i["gold"] in t for t in REPO.values()) for i in nl), sorted({i["gold"] for i in nl})[:2])
    ok("repo: evidence offsets", all(i["prompt"][e["start"]:e["end"]] in REPO[e["path"]] for i in insts for e in i["meta"]["evidence"])); verifier_tests(insts, "repo")
    ok("repo: same seed, same instance", R.generate(3, repo, "repo_callers", 8000)["prompt"] == R.generate(3, repo, "repo_callers", 8000)["prompt"])
    joined = R.generate(1, repo, "repo_importers", 8000, extra=[dict(id="other", files=[dict(path="shop/taxes.py", text="import shop.pricing\nA = 1"), dict(path="shop/pricing.py", text="B = 2")])]); ok("repo: joined repositories keep separate import roots", joined and "repo_2/" in joined["prompt"] and "repo_2/" not in joined["gold"], joined and joined["gold"])
    for st in common.STYLES:
        ctx, start = common.render_files(files, st); back = common.split_dump(ctx, common.HEADER_RE[st])
        if [(f["path"], f["text"]) for f in back] != files or any(not ctx.startswith(t, start[p]) for p, t in files): ok(f"split_dump inverts style {st}", False)
    ok("split_dump inverts all four header styles", not any("inverts style" in f for f in FAIL)); sp = collections.Counter(R.repo_split(f"org/repo{k}") for k in range(5000)); ok("repo: split by repository id", 60 < sp["dev"] < 140 and 60 < sp["test"] < 140, dict(sp))


def test_cli():
    with tempfile.TemporaryDirectory() as d:
        p = lambda x: os.path.join(d, x); run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=HERE, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        a = run("gen_code_trace.py", "--n", "6", "--lengths", "8000", "--split", "test", "--out_chat", p("c.jsonl"), "--out_pool", p("p.jsonl"), "--derivation", "none")
        rows = [json.loads(x) for x in open(p("c.jsonl"))]; pool = [json.loads(x) for x in open(p("p.jsonl"))]
        ok("cli trace: rows and format", a.returncode == 0 and len(rows) == len(pool) == 6 and set(pool[0]) == {"id", "kind", "prompt", "gold", "meta"} and set(rows[0]) == {"id", "task", "lang", "messages", "meta"} and pool[0]["kind"] == "exact" and "\n" not in rows[0]["messages"][1]["content"], a.stderr[-300:])
        ok("cli trace: pool rows score with score_row", all(verify.score_row(r["messages"][1]["content"], q) == 1.0 for r, q in zip(rows, pool)))
        with open(p("dump.txt"), "w") as f: f.write(common.render_files(list(REPO.items()), "banner")[0])
        b = run("gen_repo_tasks.py", "--dump", p("dump.txt"), "--all_repos", "--per_repo", "10", "--lengths", "8000", "--out_pool", p("r.jsonl")); rr = [json.loads(x) for x in open(p("r.jsonl"))]
        ok("cli repo: works from a concatenated dump", b.returncode == 0 and len(rr) >= 7, b.stdout.strip() + b.stderr[-300:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--per_family", type=int, default=50); a = ap.parse_args(); t0 = time.time()
    test_guards(); test_trace(a.per_family); test_determinism(); test_long(); test_repo(); test_cli(); sandbox.close_servers()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed, {time.time() - t0:.1f} s"); sys.exit(1 if FAIL else 0)
