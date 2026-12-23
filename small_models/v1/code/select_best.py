"""select_best.py NAME... [--ref REF] — pick the best evaluated model by one composite score; prints its name on the last line.

score = IFEval prompt strict + GSM8K chat + MATH-500 chat + natural-stop rate - loop rate + avg8 + MMLU + (C-Eval + CMMLU) / 2
(all in points; every term is a release criterion: instruction following, maths, stopping, no repetition, kept
knowledge, Chinese). A metric missing for any candidate is left out for all. With --ref REF the table also shows each
candidate's difference to REF (e.g. the released Instruct model). Writes nothing; evaluation files are read from evals/.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
E = "/opt/posttrain_v1/evals"
TERMS = [("ifeval_p", 1), ("gsm8k_chat", 1), ("math500_chat", 1), ("open_all_stop", 1), ("open_all_loop", -1), ("avg8", 1),
         ("mmlu", 1), ("ceval-valid", 0.5), ("cmmlu", 0.5)]


def rows(names):
    import importlib.util, io, contextlib
    spec = importlib.util.spec_from_file_location("se", os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize_evals.py"))
    old = sys.argv; sys.argv = ["x"]; m = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(m)
    sys.argv = old
    return [m.row(n) for n in names]


def main():
    a = sys.argv[1:]; ref = None
    if "--ref" in a:
        ref = a[a.index("--ref") + 1]; a = [x for x in a if x not in ("--ref", ref)]
    R = rows(a + ([ref] if ref else []))
    empty = [r["model"] for r in R if r.get("gsm8k_chat") is None]      # a candidate with no evaluation at all must not blank
    if empty:                                                             # every metric for the others: leave it out
        print("ignored (no evaluation):", empty, file=sys.stderr)
        R = [r for r in R if r["model"] not in empty]; a = [x for x in a if x not in empty]
    terms = [(k, w) for k, w in TERMS if all(r.get(k) is not None for r in R)]
    sc = {r["model"]: sum(w * r[k] for k, w in terms) for r in R}
    for r in R:
        print(r["model"], round(sc[r["model"]], 2), {k: r[k] for k, _ in terms}, file=sys.stderr)
    cand = [r["model"] for r in R if r["model"] != ref] or [ref]
    best = max(cand, key=lambda n: sc[n])
    print("terms", [k for k, _ in terms], "ref", ref, sc.get(ref), file=sys.stderr)
    print(best)


if __name__ == "__main__":
    main()
