"""summarize_evals.py NAME... — one table row per evaluated model from evals/NAME/ (lm-eval) and evals/chat_NAME.json (chat_eval)."""
import glob, json, os, sys
E = "/opt/posttrain_v1/evals"
AVG8 = {"arc_easy": "acc_norm,none", "arc_challenge": "acc_norm,none", "piqa": "acc_norm,none", "winogrande": "acc,none",
        "boolq": "acc,none", "openbookqa": "acc_norm,none", "sciq": "acc_norm,none", "hellaswag": "acc_norm,none"}


def res(d):
    out = {}
    for f in glob.glob(os.path.join(d, "**", "results_*.json"), recursive=True):
        out.update(json.load(open(f))["results"])
    return out


def row(n):
    r = {"model": n}
    a = res(os.path.join(E, n, "avg8"))
    if all(k in a for k in AVG8):
        r["avg8"] = round(100 * sum(a[k][m] for k, m in AVG8.items()) / 8, 2)
    m = res(os.path.join(E, n, "mmlu"))
    if "mmlu" in m:
        r["mmlu"] = round(100 * m["mmlu"]["acc,none"], 2)
    zf = os.path.join(E, n, "zh_mc.json")
    if os.path.exists(zf):
        z = json.load(open(zf)); r["ceval-valid"] = z.get("ceval"); r["cmmlu"] = z.get("cmmlu")
    i = res(os.path.join(E, n, "ifeval"))
    t = "ifeval_local" if "ifeval_local" in i else "ifeval"
    if t in i:
        r["ifeval_p"] = round(100 * i[t]["prompt_level_strict_acc,none"], 2)
        r["ifeval_i"] = round(100 * i[t]["inst_level_strict_acc,none"], 2)
    c = os.path.join(E, f"chat_{n}.json")
    if os.path.exists(c):
        r.update({k: v for k, v in json.load(open(c)).items() if k not in ("model", "seconds")})
    return r


rows = [row(n) for n in sys.argv[1:]]
keys = ["model", "avg8", "mmlu", "ceval-valid", "cmmlu", "ifeval_p", "ifeval_i", "gsm8k_chat", "math500_chat", "open_all_stop",
        "open_all_loop", "open_all_len_tok", "open_zh_stop", "open_zh_loop"]
print("| " + " | ".join(keys) + " |"); print("|" + "---|" * len(keys))
for r in rows:
    print("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
