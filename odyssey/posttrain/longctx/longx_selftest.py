#!/usr/bin/env python3
"""CPU self-test of longx (no GPU, no vLLM): metric unit tests, request length checks in both render modes, and an
end-to-end longx_run with the fake engine (oracle -> top score, empty -> 0). Prints numbers only, never dataset text.

  taskset -c 64-71 nice -n 19 /opt/vllm-venv/bin/python longx_selftest.py [--lengths 4k,8k] [--benches ...]
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longx_common as C
import longx_metrics as M

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def metric_tests():
    print("[metrics]")
    check(abs(M.qa_f1_score("The Eiffel Tower", "eiffel tower") - 1.0) < 1e-9, "qa_f1 normalisation")
    check(abs(M.qa_f1_score("red blue", "red green") - 0.5) < 1e-9, "qa_f1 partial = 0.5")
    check(M.rouge_l_f("the cat sat on the mat", "the cat sat on the mat") > 0.999, "rouge-l identical = 1")
    check(M.rouge_l_f("", "x y") == 0.0, "rouge-l empty = 0")
    r = M.rouge_l_f("police killed the gunman", "the gunman was shot by police")
    check(0.0 < r < 1.0, f"rouge-l partial in (0,1): {r:.4f}")
    check(M.classification_score("Type: LOC", "LOC", all_classes=["LOC", "HUM", "NUM"]) == 1.0, "classification hit")
    check(M.retrieval_score("Paragraph 12", "Paragraph 12") == 1.0 and M.retrieval_score("Paragraph 3 or 12", "Paragraph 12") == 0.5,
          "retrieval score")
    check(M.count_score("There are 7", "7") == 1.0, "count score")
    check(M.code_sim_score("x = foo(1)\n", "x = foo(1)") == 1.0, "code_sim identical line")
    check(M.mrcr_grade("abcXYZ hello", "abcXYZ hello", "abcXYZ") == 1.0 and M.mrcr_grade("hello", "abcXYZ hello", "abcXYZ") == 0.0,
          "mrcr prefix rule")
    check(M.lbv2_extract("**The correct answer is (C)**") == "C" and M.lbv2_extract("C") is None, "lbv2 extraction")
    check(M.ib_score("passkey", "The pass key is 71432.", ["71432"]) == 1.0, "ib passkey")
    check(M.ib_score("longbook_choice_eng", "B", ["opt2"], ["opt1", "opt2", "opt3", "opt4"]) == 1.0, "ib choice letter")
    check(M.qa_f1_zh_score("北京大学", "北京大学") == 1.0, f"qa_f1_zh identical (jieba={M.HAVE_JIEBA})")


def length_tests(tok, benches, lengths):
    print("[lengths] every request must fit L in chat AND base rendering; synthetic fill >= 0.93")
    import longx_run as R
    pc, pb = C.Prompter(tok, "chat"), C.Prompter(tok, "base")

    class A:
        n, n_at, niah_reps, n_nolima, n_lbv2, ruler_tasks, seed, rebuild = 2, {}, 1, 8, 6, None, 0, True
    for b in benches:
        for lname, L in lengths:
            t0 = time.time()
            reqs, _ = R.build_requests(tok, b, L, A, log=lambda m: None)
            if not reqs:
                print(f"  --   {b} {lname}: no requests (empty bin)"); continue
            worst, fills, cut = 0, [], 0
            for r in reqs:
                n = max(len(pc.render(r)), len(pb.render(r))) + r["max_new"]
                worst = max(worst, n)
                fills.append(n / L)
                cut += C.fit_prompt(tok, pb, r, L)[2] > 0 or C.fit_prompt(tok, pc, r, L)[2] > 0
            syn = b in ("ruler", "niah", "nolima")
            check(worst <= L and (not syn or min(fills) >= 0.93),
                  f"{b} {lname}: n={len(reqs)} max_total={worst} (L={L}) fill min/mean {min(fills):.3f}/{sum(fills) / len(fills):.3f}"
                  f" runtime_cuts={cut} build {time.time() - t0:.0f}s")


def e2e_tests(benches, lengths):
    print("[e2e] longx_run --engine fake:oracle / fake:empty")
    ln = ",".join(l for l, _ in lengths)
    for pol, want in (("oracle", "high"), ("empty", "zero")):
        name = f"selftest_{pol}"
        cmd = [sys.executable, str(HERE / "longx_run.py"), "--name", name, "--engine", f"fake:{pol}", "--benches",
               ",".join(benches), "--lengths", ln, "--n", "2", "--niah-reps", "1", "--n-nolima", "8", "--n-lbv2", "6",
               "--force"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        check(p.returncode == 0, f"longx_run fake:{pol} exit {p.returncode} " + (p.stderr[-300:] if p.returncode else ""))
        for b in benches:
            for l, _ in lengths:
                f = C.RESULTS / name / f"{b}_{l}.json"
                if not f.exists():
                    check(False, f"{name} missing {f.name}"); continue
                r = json.loads(f.read_text())
                s = r["metrics"].get("score")
                if s is None:
                    print(f"  --   {name} {b} {l}: empty"); continue
                ok = (s >= 90.0) if want == "high" else (s <= 1.0)
                check(ok, f"{name} {b} {l}: score {s} per_task {json.dumps(r['metrics'].get('per_task'))[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", default="ruler,niah,nolima,longbench,longbench_v2,mrcr,infinitebench")
    ap.add_argument("--lengths", default="4k,8k")
    ap.add_argument("--skip-e2e", action="store_true")
    a = ap.parse_args()
    metric_tests()
    tok = C.Tok()
    benches, lengths = a.benches.split(","), C.parse_lengths(a.lengths)
    length_tests(tok, benches, lengths)
    if not a.skip_e2e:
        e2e_tests(benches, lengths)
    print(f"[selftest] {'ALL OK' if not FAILS else str(len(FAILS)) + ' FAILED'}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
