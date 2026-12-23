"""fsum.py NAME... — table of the fast screening metrics (fchat_ + fifeval_), first row is the reference."""
import json, sys
K = [("ifeval_p", 1), ("ifeval_i", 1), ("gsm8k_chat", 1), ("math500_chat", 1), ("open_all_stop", 1), ("open_all_loop", -1), ("open_all_len_tok", 0), ("open_zh_stop", 1), ("open_zh_loop", -1)]
rows = []
for n in sys.argv[1:]:
    try:
        d = json.load(open(f"/opt/posttrain_v1/evals/fchat_{n}.json")); d.update(json.load(open(f"/opt/posttrain_v1/evals/fifeval_{n}.json")))
    except Exception:
        continue
    rows.append((n, d))
print("| model | " + " | ".join(k for k, _ in K) + " | worse than ref |"); print("|---" * (len(K) + 2) + "|")
ref = rows[0][1] if rows else {}
for n, d in rows:
    worse = [k for k, s in K if s and ref and (d[k] - ref[k]) * s < -0.01]
    print(f"| {n} | " + " | ".join(str(d.get(k)) for k, _ in K) + f" | {', '.join(worse) if n != rows[0][0] else '—'} |")
