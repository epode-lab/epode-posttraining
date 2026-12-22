#!/usr/bin/env python3
"""Tests of the reasoning pipeline: nice -n 19 python3 test_reasoning.py  (standard library, one process plus short code-test children)."""
import ast, collections, json, os, random, re, sys, tempfile, time, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_think_rows as B, rl_rewards as R, think_eval as E, think_format as F


def engine_function(path, name, extra=()):
    """One function of an engine module, without importing it (the engine needs torch)."""
    with open(os.path.join(HERE, "..", "engine", path), encoding="utf-8") as f: tree = ast.parse(f.read())
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == name) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in extra)]
    ns = {"re": re}; exec(compile(ast.Module(body, []), path, "exec"), ns); return ns[name]


class Format(unittest.TestCase):
    def test_round_trip(self):
        for th, an in (("2+2=4.\nSo four.", "The answer is $\\boxed{4}$."), ("先算二加二。", "答案是 4。\n\n第二段"), ("a < b </thin", "x = `<b>`")):
            r = F.join(th, an); self.assertEqual(F.split(r), (th, an, True)); self.assertEqual(F.strip(r), an); self.assertEqual(F.validate(r, "think"), [])
            self.assertEqual(F.split(r[len(F.PREFILL):], prefilled=True), (th, an, True)); self.assertEqual(F.split(r, prefilled=True), (th, an, True))
        self.assertEqual(F.split("plain"), ("", "plain", True))
        for bad in (("", "a"), ("t", " "), ("t <think>", "a"), ("t", "</think>a")): self.assertRaises(ValueError, F.join, *bad)

    def test_validator_branches(self):
        for reply, code, answer in (
            ("pre <think>\nabc\n</think>\n\nans", "text_before", "ans"), ("abc</think>ans", "missing_open", "ans"), ("</think><think>abc</think>ans", "missing_open", "ans"),
            ("<think>\nabc 42", "unterminated", ""), ("<think>a</think>ans<think>more", "unterminated", ""), ("<think>a<think>b</think>c</think>ans", "nested_tags", "ans"),
            ("<think>a</think>x<think>b</think>ans", "multiple_blocks", "ans"), ("<think>\n\n</think>\n\nans", "empty_thinking", "ans"), ("<think>abc</think>\n", "empty_answer", "")):
            self.assertIn(code, F.validate(reply, "think"), reply); self.assertEqual(F.split(reply)[1:], (answer, False), reply); self.assertEqual(F.validate(reply, "direct"), ["unexpected_block"])
        self.assertEqual(F.validate("ans", "think"), ["no_block"]); self.assertEqual(F.validate("ans", "direct"), []); self.assertEqual(F.validate(" ", "direct"), ["empty_answer"])
        self.assertEqual(F.validate(" ", "think"), ["no_block", "empty_answer"]); self.assertRaises(ValueError, F.validate, "x", "fast")
        long = " ".join(f"step {i} gives {i * i}" for i in range(20))
        for th, an in ((long, long), (long, "Sure. " + long + " Done."), (long + " ok", "So: " + long)): self.assertEqual(F.validate(F.join(th, an), "think"), ["thinking_copies_answer"])
        self.assertEqual(F.validate(F.join(long + " so 361", "361"), "think"), [])

    def test_switch(self):
        U = lambda c: {"role": "user", "content": c}; A = lambda c: {"role": "assistant", "content": c}
        m = F.with_mode([U("Q")], "think"); self.assertEqual(m[0]["content"], "Q\n\n/think"); self.assertEqual(F.requested_mode(m), "think")
        self.assertEqual(F.with_mode(m, "think"), m); self.assertEqual(F.with_mode(m, "direct"), [U("Q")])
        for s in ("run ls /think", "/think about it", "x\n/thinking", "x\n/think\ny"): self.assertFalse(F.has_switch(s), s)
        chat = m + [A(F.join("abc", "ans"))] + [U("Q2")]
        self.assertEqual(F.requested_mode(chat), "direct"); self.assertEqual(F.with_mode(chat, "direct"), [U("Q"), A("ans"), U("Q2")]); self.assertEqual(chat[0]["content"], "Q\n\n/think")
        self.assertEqual(F.with_mode(chat, "think"), [U("Q"), A("ans"), U("Q2\n\n/think")])
        final = F.with_mode([U("Q"), A(F.join("abc", "ans"))], "think"); self.assertEqual(final[1]["content"], F.join("abc", "ans"))
        self.assertRaises(ValueError, F.with_mode, [A("x")], "think"); self.assertRaises(ValueError, F.with_mode, [U("x")], "fast")

    def test_convert(self):
        th, an = F.convert_math("3 apples plus 4 apples is $3+4=\\boxed{7}$ apples.\n\nThe final answer is $\\boxed{7}$."); self.assertEqual((th, an), ("3 apples plus 4 apples is $3+4=7$ apples.", "The answer is $\\boxed{7}$."))
        th, an = F.convert_math("We simplify the ratio first.\n\n**Final Answer:** \\boxed{\\frac{3}{4}}"); self.assertIn("\\frac{3}{4}", th); self.assertNotIn("boxed", th)      # the value would be lost: kept
        self.assertEqual(F.convert_math("Three plus four gives us a total of 7.")[1], "The answer is $\\boxed{7}$."); self.assertIsNone(F.convert_math("no number")); self.assertIsNone(F.convert_math("$\\boxed{7}$")[0])
        self.assertEqual(F.convert_math("三加四等于七，也就是3+4=7，所以一共有7个苹果。\n因此，答案是 $\\boxed{7}$。", zh=True), ("三加四等于七，也就是3+4=7，所以一共有7个苹果。", "答案是 $\\boxed{7}$。"))
        code = "We walk over the list once and keep the maximum.\n\nHere is the code:\n```python\ndef f(x):\n    return max(x)\n```\nIt is linear."
        self.assertEqual(F.convert_code(code), ("We walk over the list once and keep the maximum.", "```python\ndef f(x):\n    return max(x)\n```"))
        self.assertIsNone(F.convert_code("Here is the code:\n```python\npass\n```")[0]); self.assertIsNone(F.convert_code("def f(): pass"))
        self.assertEqual(F.convert_choice("Paris is the capital of France. So the answer is (C)."), ("Paris is the capital of France.", "The answer is (C)."))
        self.assertEqual(F.convert_choice("The answer is (C). Paris is the capital."), (None, "The answer is (C).")); self.assertEqual(F.convert_choice("C", letter_only=True), (None, "C"))
        self.assertEqual(F.convert_exact("The log lists four entries and two are errors.\nAnswer: **2**"), ("The log lists four entries and two are errors.", "Answer: 2"))
        self.assertEqual(F.convert_exact("日志里一共有四条记录，其中两条是错误，因此计数为二。\n答案：2", zh=True)[1], "答案：2")


    def test_long_runs_stay_fast(self):
        t = time.time()
        for run in (" " * 20000, "\n" * 20000, "# *" * 7000, "\\boxed{" * 300): s = "a. " + run + "x"; F.cut_closing(s); F.exact_value(s); F.has_switch(s); F.with_mode([{"role": "user", "content": s}], "think"); E.letter_new(s); F.unbox(s)
        self.assertLess(time.time() - t, 5)


class Rows(unittest.TestCase):
    @staticmethod
    def problem(i, right, total=8, **kw):
        good = [f"Box {i} holds {i} red and {j + 2} blue balls, and {j + 2} are removed.\nThat leaves {i}+{j + 2}-{j + 2}={i} balls in step {'abcdefgh'[j] * 3}.\n\nThe answer is $\\boxed{{{i}}}$." for j in range(right)]
        texts = good + ["The answer is $\\boxed{-1}$."] * (total - right)
        return dict(dict(id=f"p_{i:03d}", kind="math", prompt=f"How many balls are left in box {i}?", gold=str(i), src="toy", samples=[dict(text=t, finish=True, ok=j < right, n_tok=F.est_tokens(t)) for j, t in enumerate(texts)]), **kw)

    def build(self, files, *opts):
        with tempfile.TemporaryDirectory() as d:
            ps = []
            for n, rows in enumerate(files):
                ps.append(os.path.join(d, f"s{n}.jsonl"))
                with open(ps[-1], "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
            so, se = sys.stdout, sys.stderr; sys.stdout = sys.stderr = open(os.devnull, "w")
            try: man = B.main([os.path.join(d, "out"), *ps, *opts])
            finally: sys.stdout.close(); sys.stdout, sys.stderr = so, se
            def rd(n):
                with open(os.path.join(d, "out", n), encoding="utf-8") as f: return f.read()
            return [json.loads(l) for l in rd("train.jsonl").splitlines()], [json.loads(l) for l in rd("dev.jsonl").splitlines()], man, rd("train.jsonl") + rd("dev.jsonl")

    def test_counts_and_ratio(self):
        rows = [self.problem(i, 3) for i in range(100, 140)] + [self.problem(i, 6) for i in range(200, 240)] + [self.problem(i, 8) for i in range(300, 340)] + [self.problem(400, 0), self.problem(401, 1)]
        tr, dv, man, _ = self.build([rows], "--think-share", "none", "--dev", "0", "--multi-turn", "0")
        self.assertEqual(man["difficulty"], {"math": {"easy": 40, "hard": 41, "medium": 40, "unsolved": 1}}); n = collections.Counter((r["mode"], r["id"][2]) for r in tr)
        self.assertEqual((n["think", "1"], n["think", "2"], n["direct", "1"], n["direct", "2"], n["direct", "3"]), (80, 40, 40, 40, 40)); self.assertTrue(2 <= n["think", "3"] <= 20)
        self.assertEqual((n["think", "4"], n["direct", "4"]), (1, 0)); self.assertFalse(dv)                     # one lucky sample in eight: no bare answer
        for r in tr:
            u, a = r["messages"]; self.assertEqual(F.requested_mode(r["messages"]), r["mode"]); self.assertEqual(F.validate(a["content"], r["mode"]), [])
            self.assertEqual(E.extract("math", a["content"]), str(int(r["id"].split("_")[1]))); self.assertEqual(a["content"].count("\\boxed"), 1)
        for x in (0.5, 0.25):
            tr, _, man, _ = self.build([rows], "--think-share", str(x), "--dev", "0"); t = sum(r["mode"] == "think" for r in tr); self.assertAlmostEqual(t / len(tr), x, delta=0.01)

    def test_dedup_determinism_split(self):
        a = [self.problem(i, 4) for i in range(100, 160)]; b = [self.problem(i, 5, id=f"q_{i}", prompt=f"How many  balls are left in box {i}?") for i in range(100, 160)]
        o = ("--dev", "0.2", "--multi-turn", "0.5"); t1, d1, m1, s1 = self.build([a, b], *o); _, _, _, s2 = self.build([b[::-1], a], *o); self.assertEqual(s1, s2)
        self.assertEqual((m1["problems"], m1["input"]["merged_duplicate_problems"]), (60, 60)); self.assertEqual(m1["dropped"]["duplicate_sample"], 240); self.assertEqual(len({r["id"] for r in t1 + d1}), len(t1 + d1))
        last = lambda rs: {F.strip_switch(r["messages"][-2]["content"]) for r in rs}; every = lambda rs: {F.strip_switch(m["content"]) for r in rs for m in r["messages"] if m["role"] == "user"}
        self.assertTrue(d1); self.assertFalse(every(t1) & last(d1)); self.assertFalse(every(d1) & last(t1)); multi = [r for r in t1 + d1 if len(r["messages"]) == 4]
        self.assertEqual(len(multi), m1["input"]["multi_turn_rows"]); self.assertTrue(multi)
        for r in multi: self.assertNotIn(F.OPEN, r["messages"][1]["content"]); self.assertFalse(F.has_switch(r["messages"][0]["content"])); self.assertEqual(F.requested_mode(r["messages"]), r["mode"])
        _, _, m, _ = self.build([a[:1], [dict(b[0], gold="999")]]); self.assertEqual((m["problems"], m["dropped"]["problem_conflicting_gold"]), (0, 1))

    def test_kinds_and_rejects(self):
        S = lambda t, ok=True, **k: dict(text=t, finish=True, ok=ok, n_tok=F.est_tokens(t), **k); line = "This very same long line of reasoning is repeated here."
        think_if = F.join("The user wants two lowercase words about the sea, so I pick them.", "blue waves")
        rows = [dict(id="c_1", kind="code", prompt="Write f.", tests="assert f([1])==1", samples=[S("Scan the list once and return the largest value that was seen so far.\n```python\ndef f(x):\n    return max(x)\n```"), S("no", False)]),
                dict(id="m_1", kind="mc", prompt="Capital?\n(A) Rome (B) Paris", gold="B", samples=[S("Rome is the capital of Italy, while Paris is the capital of France, which is asked here.\nThe answer is (B)."), S("(B) Paris"), S("x", False)]),
                dict(id="e_1", kind="exact", prompt="Count.", gold="2", samples=[S("There are four entries in the log and exactly 2 of them are errors.\nAnswer: 2"), S("x", False)]),
                dict(id="i_1", kind="if", prompt="Two lowercase words.", samples=[S("blue sea"), S(think_if), S(think_if + " now", scored="answer"), S("X", False)]),
                dict(id="r_1", kind="math", prompt="Rep?", gold="5", samples=[S(f"{line}\n{line}\n2+3=5.\nThe answer is $\\boxed{{5}}$."), S("We add the two numbers two and three together. Then 2+3=6 as wanted.\nThe answer is $\\boxed{5}$."), S("x", False)])]
        tr, _, man, _ = self.build([rows], "--dev", "0", "--multi-turn", "0", "--think-share", "none"); got = {(r["kind"], r["mode"]): r["messages"][-1]["content"] for r in tr}
        self.assertEqual(set(got), {(k, m) for k in ("code", "mc", "exact", "if") for m in F.MODES} | {("math", "direct")}); self.assertEqual(got["mc", "direct"], "The answer is (B)."); self.assertEqual(got["exact", "direct"], "Answer: 2")
        self.assertNotIn("```", F.split(got["code", "think"])[0]); self.assertEqual(F.strip(got["if", "think"]), "blue waves now"); self.assertEqual(man["dropped"]["if_think_not_scored_on_answer"], 1); self.assertEqual(man["dropped"]["reasoning_rejected"], 2)

    def test_quality_order(self):
        q = lambda t: B.quality("math", t, "The answer is $\\boxed{7}$.", F.est_tokens(t)); short = "Three and four are added. This gives 3+4=7."
        self.assertGreater(q(short), q(short.replace("This", "Wait, maybe I think this"))); self.assertGreater(q(short), q(" ".join(f"Look at item {i} now." for i in range(80)) + " " + short))
        self.assertIsNone(q("Three and four are added. This gives 3+4=8.")); self.assertIsNone(q("This gives 3+4=8. The answer is 7.")); self.assertIsNotNone(q("Three and four are added. So the answer is 3+4 = 7.")); self.assertEqual(B.consistency("mc", "So the answer is (A) here.", "The answer is (B)."), 0.0)


class Extraction(unittest.TestCase):
    def test_tricky(self):
        X = E.extract
        self.assertEqual(X("math", "<think>\nMaybe 12, or 15. $\\boxed{15}$\n</think>\n\nThe answer is $\\boxed{12}$."), "12"); self.assertEqual(X("math", "<think>\nIt is $\\boxed{15}$\n</think>\n\nIt is 1,250 dollars."), "1250")
        self.assertIsNone(X("math", "<think>\nSo it is $\\boxed{15}$")); self.assertFalse(E.score("math", "<think>\nSo it is $\\boxed{15}$", "15")); self.assertEqual(X("math", "5 and then \\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")
        self.assertEqual(X("mc", "<think>\nThe answer is (A)? No, (B) or (D).\n</think>\n\nThe answer is (C)."), "C"); self.assertIsNone(X("mc", "<think>\nThe answer is (A)"))
        self.assertEqual(X("code", "<think>\n```python\nbad = 1\nbad = 2\nbad = 3\n```\n</think>\n\n```python\nx = 1\n```"), "x = 1\n"); self.assertEqual(X("exact", "<think>\nAnswer: 3\n</think>\n\n答案：**五**"), "五")
        self.assertEqual(X("exact", "Answer: 3\nAnswer: 4"), "4"); self.assertIsNone(X("exact", "line\nline")); self.assertEqual(X("exact", "blue"), "blue"); self.assertRaises(ValueError, X, "ifeval", "x")

    def test_equality(self):
        for a, b, y in (("1/2", "\\dfrac{1}{2}", 1), ("0.5", "\\frac12", 1), ("1,000", "1000", 1), ("90^\\circ", "90", 1), ("(1,234)", "1234", 0), ("7", "8", 0), ("x=3", "3", 1), (None, "3", 0), ("1/0", "2", 0)): self.assertEqual(E.math_equal(a, b), bool(y), (a, b))
        self.assertTrue(E.score("exact", "Answer: Blue Sea.", ["red", "blue sea"])); self.assertTrue(E.score("mc", "(B) because", "(B)")); self.assertRaises(ValueError, E.score, "code", "x")

    def test_same_letter_rule_as_engine(self):
        f = engine_function("pt_eval.py", "letter_new", ("_ANS",))
        for t in ("The answer is (C).", "A good idea. I think B", "(D) x, because (A)", "答案是 B", "\\boxed{E}", "nothing", "", "Answer: C\nThe correct option is D."): self.assertEqual(E.letter_new(t), f(t), t)

    def test_report_and_bootstrap(self):
        rows = [dict(task="math", id=0, reply=F.join("abc def", "7"), ok=True, n_tok=100), dict(task="math", id=1, reply="<think>\nabc", ok=False, n_tok=50), dict(task="math", id=2, reply="7", ok=True, n_tok=1), dict(task="math", id=3, reply="a</think>7", ok=True, n_tok=9)]
        r = E.report(rows, "think")["math"]; self.assertEqual((r["acc"], r["malformed_pct"], r["unterminated_pct"], r["no_block_pct"]), (75.0, 50.0, 25.0, 25.0)); self.assertAlmostEqual((r["think_tokens"] + r["answer_tokens"]) * 4, 160, delta=0.5)
        self.assertEqual(E.report(rows, "direct")["math"]["unexpected_block_pct"], 75.0); self.assertEqual(E.token_cost(F.join("a b c", "d e"), count=lambda s: len(s.split())), (3, 2))
        a = [1] * 70 + [0] * 30; b = [1] * 50 + [0] * 50; p = E.paired_bootstrap(a, b); self.assertEqual((p["diff"], p["a_better"], p["b_better"]), (20.0, 20, 0)); self.assertTrue(8 < p["ci"][0] < 20 < p["ci"][1] < 32); self.assertEqual(p, E.paired_bootstrap(a, b))
        self.assertEqual(E.paired_bootstrap([1, 0], [1, 0])["ci"], [0.0, 0.0]); self.assertEqual(E.paired_bootstrap([1] * 5, [0] * 5)["sign_test_p"], 0.0625); self.assertRaises(ValueError, E.paired_bootstrap, [1], [])
        c = E.compare_modes(rows, [dict(x, ok=False) for x in rows[:3]])["math"]; self.assertEqual((c["n"], c["unmatched"], c["a_better"]), (3, 1, 2)); self.assertRaises(ValueError, E.compare_modes, rows + rows, rows)


class Rewards(unittest.TestCase):
    def near(self, a, b): self.assertEqual(len(a), len(b)); [self.assertAlmostEqual(x, y, places=6) for x, y in zip(a, b)]

    def test_advantages_by_hand(self):
        r = [1, 0, 0, 0]; s = 3 ** 0.5; A = lambda *a, **k: R.advantages(*a, **k)[0]
        self.near(A(r, 4), [s, -1 / s, -1 / s, -1 / s]); self.near(A(r, 4, "mean"), [.75, -.25, -.25, -.25]); self.near(A(r, 4, "loo"), [1, -1 / 3, -1 / 3, -1 / 3]); self.near(A(r, 4, "rank"), [1, -1 / 3, -1 / 3, -1 / 3])
        self.near(A([.1, .9, .5, .5], 4, "rank"), [-1, 1, 0, 0]); self.near(A(r, 4, adv_clip=1.0, neg_scale=0.5), [1, -.5 / s, -.5 / s, -.5 / s]); self.near(A([1, .98], 2, sd_floor=.25), [.04, -.04]); self.near(A([1, .98], 2), [1, -1])
        self.near(A([1, 0, 1, 0, 0], [2, 3]), [1, -1, 2 ** .5, -2 ** -.5, -2 ** -.5]); self.near(A([1, None, 0], 3), [1, 0, -1])
        self.assertEqual(R.advantages([1, 1, 1, 0, 0], 5, "rft", texts=["ccc", "a", "a", "", "bb"]), ([1.0, 1.0, 0, 0, 0], 1))

    def test_degenerate(self):
        rw = [1, 1, 0, 0, 1, 0]
        for algo in ("grpo", "mean", "loo", "rank"):
            adv, used = R.advantages(rw, 2, algo); self.assertEqual((adv[:4], used), ([0.0] * 4, 1)); self.assertEqual(R.advantages([1, 0], 1, algo), ([0.0, 0.0], 0)); self.assertEqual(R.advantages([], 4, algo), ([], 0)); self.assertEqual(R.advantages([None, None], 2, algo), ([0.0, 0.0], 0))
        self.near(R.advantages(rw, 2, equal="global")[0], [.25, .25, -.25, -.25, 1, -1]); self.near(R.advantages(rw, 2, equal="keep_best")[0], [.25, .25, 0, 0, 1, -1]); self.assertEqual(R.advantages([1, 1], 2, equal="global"), ([0.0, 0.0], 0))
        for bad in (dict(rw=[1, 0, 1], k=2), dict(rw=[float("nan"), 0], k=2), dict(rw=[1, 0], k=2, algo="x"), dict(rw=[1, 0], k=2, equal="x"), dict(rw=[1, 0], k=2, algo="rft")): self.assertRaises(ValueError, R.advantages, **bad)

    def test_same_as_engine(self):
        old = engine_function("pt_rl.py", "advantages"); rng = random.Random(3)
        for _ in range(200):
            k = rng.choice((2, 4, 8)); rw = [float(rng.random() < 0.4) for _ in range(k * 6)]; tx = ["x" * rng.randrange(1, 6) for _ in rw]; a = (k, rng.choice(("grpo", "rft")), rng.choice((1.0, 3.0)), rng.choice((0.5, 1.0)), 2, tx)
            o, n = old(rw, *a), R.advantages(rw, *a); self.near(o[0], n[0]); self.assertEqual(o[1], n[1])

    def test_diagnostics(self):
        rw = [1, 0, 1, 1, 0, 0]; d = R.diagnostics(rw, 2, R.advantages(rw, 2)[0]); self.assertEqual((d["signal"], d["all_best"], d["all_low"], d["ess"], d["ess_groups"], d["negative_mass"]), (.3333, .3333, .3333, 2.0, 1.0, .5))
        self.assertEqual(R.diagnostics([1, 0, 0, 0], 4, [3, -1, -1, -1])["ess"], 3.0); self.assertEqual(R.diagnostics([0, 0], 2, [0, 0])["ess"], 0.0)

    def test_reward_terms(self):
        good = F.join("Two plus three is five.", "The answer is $\\boxed{5}$."); q = lambda **k: R.reward_of(R.Sample(**{**dict(text=good, stopped=True, correct=True, mode="think", n_tok=100), **k}))[0]
        self.assertAlmostEqual(q(), 1.15); self.assertAlmostEqual(q(n_tok=1800), 1.10); self.assertAlmostEqual(q(n_tok=99999), 1.05); self.assertAlmostEqual(q(correct=False), .15); self.assertAlmostEqual(q(correct=False, n_tok=99999), .15)
        self.assertAlmostEqual(q(stopped=False), .10); self.assertAlmostEqual(q(mode="direct"), .10); self.assertAlmostEqual(q(correct=False, share=.5), .30); self.assertRaises(ValueError, R.RewardConfig, partial=1.0); self.assertRaises(ValueError, R.RewardConfig, gates=("x",))
        self.assertAlmostEqual(R.reward_of(R.Sample("5", True, True, n_tok=1), extra={"zh": (0.2, lambda s, c: 0.5)})[0], 1.25)

    def test_rewards_and_code(self):
        self.assertEqual(R.run_tests("def f(x): return x", "assert f(1)==1\nassert f(2)==3\nassert f(3)==3"), (2, 3)); self.assertEqual(R.run_tests("import sys; sys.exit(0)", "assert False"), (0, 1)); self.assertEqual(R.run_tests("import os; os._exit(0)", "assert False"), (0, 1))
        self.assertEqual(R.run_tests("while True: pass", "assert True", timeout=1), (0, 1)); self.assertEqual(R.run_tests("def f(): return 1", "def check(g):\n    assert g()==1\ncheck(f)"), (1, 1)); self.assertEqual(R.run_tests("x = 1", ""), (0, 1))
        rows = [dict(kind="math", gold="5"), dict(kind="code", tests="assert f(1)==1\nassert f(2)==2")]; code = lambda b: f"```python\ndef f(x): return {b}\n```"
        tx = [F.join("I first thought of 6, then 2+3=5.", "\\boxed{5}"), "<think>\nIt is \\boxed{5}", code("x"), code("1")]
        self.near(R.rewards(rows, tx, [True] * 4, 2, modes=["think", "direct"]), [1.15, .10, 1.15, .30]); self.near(R.rewards(rows, tx, [True, True, False, True], 2, modes=["think", "direct"], cfg=R.BINARY), [1, 0, 0, 0])
        rw, S, parts = R.rewards([dict(kind="if")], ["a", "b"], [True, True], 2, verify=lambda r, t: t == "a", details=True); self.assertEqual([s.correct for s in S], [True, False]); self.assertAlmostEqual(sum(parts[0].values()), rw[0]); self.assertRaises(ValueError, R.rewards, rows, tx, [True], 2)


if __name__ == "__main__": unittest.main()
