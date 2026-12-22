"""build_mix.py CONFIG.json — filter, dedup, decontaminate, verify, split and sample one SFT mixture (spec section 4).

Stages per source, in order: schema/order checks + text-quality filters (filters.py, the model's own tokenizer) ->
exact dedup (NFC + whitespace-normalized sha256, across all sources) -> near dedup (MinHash 128 perms, word 5-grams,
Jaccard 0.85, across all sources) -> benchmark decontamination (decontam.py index, any hit drops the row) ->
domain checks (math: final answer present, OpenMathInstruct-2 checked against expected_answer with math_verify;
code: every python block parses) -> dev split (2 % by id hash, never trained) -> token-budget sampling.
A source that runs out before its budget is recorded as a shortfall; nothing is repeated.

Outputs in cfg.out: train.jsonl / dev.jsonl ({"ids","mask","src","id"}), rows_train.jsonl (the chosen rows, text),
MANIFEST.json (revisions, per-source counts, reject reasons, tokens, shortfalls).
"""
import hashlib, json, os, random, re, sys, time, unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_render import Renderer
from filters import check
from decontam import Index

BOXED = re.compile(r"\\boxed\{")
PYBLOCK = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S)


def norm_text(msgs):
    t = "\n".join(m["role"] + ": " + m["content"] for m in msgs)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip().lower()


def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None


def domain_check(row):
    a = row["messages"][-1]["content"]
    if row["domain"] == "math":
        b = last_boxed(a)
        if b is None:
            return "no_final_answer", False
        if row.get("answer") is not None:
            from math_verify import parse, verify
            try:
                ok = bool(verify(parse("$" + str(row["answer"]) + "$"), parse("$" + b + "$")))
            except Exception:
                ok = False
            return (None, True) if ok else ("answer_mismatch", False)
        return None, False
    if row["domain"] == "code":
        import ast
        blocks = PYBLOCK.findall(a)
        for b in blocks:
            try:
                ast.parse(b)
            except Exception:
                return "python_syntax", False
        return None, False          # no tests: unverified, kept in its own tagged slice
    return None, False


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    out = cfg["out"]; os.makedirs(out, exist_ok=True)
    rnd = random.Random(cfg.get("seed", 1219))
    R = Renderer(cfg["tokenizer"])
    ntok = lambda s: len(R.enc(s))
    idx = Index.load(cfg["decontam_index"])
    lim = cfg["limits"]
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=0.85, num_perm=128)
    seen_exact = set()
    man = dict(config=cfg, revisions=json.load(open(os.path.join(cfg["raw_dir"], "REVISIONS.json"))), sources={})
    pools = {}
    for src, budget in cfg["budgets"].items():
        p = os.path.join(cfg["raw_dir"], f"{src}.jsonl")
        st = dict(budget_tokens=budget, read=0, rejects=Counter(), verified=0)
        man["sources"][src] = st
        if not os.path.exists(p):
            st["missing"] = True; continue
        rows = [json.loads(l) for l in open(p)]
        rnd.shuffle(rows)
        keep = []
        t0 = time.time()
        for r in rows:
            st["read"] += 1
            why = check(r, ntok, lim)
            if why is None:
                key = hashlib.sha256(norm_text(r["messages"]).encode()).hexdigest()
                if key in seen_exact:
                    why = "dup_exact"
                else:
                    seen_exact.add(key)
                    mh = MinHash(num_perm=128)
                    w = norm_text(r["messages"]).split()
                    for i in range(max(1, len(w) - 4)):
                        mh.update(" ".join(w[i:i + 5]).encode())
                    if lsh.query(mh):
                        why = "dup_near"
                    else:
                        lsh.insert(r["id"], mh)
            if why is None and idx.hits("\n".join(m["content"] for m in r["messages"])):
                why = "contaminated"
            if why is None:
                why, ver = domain_check(r)
                r["verified"] = ver; st["verified"] += int(ver and why is None)
            if why:
                st["rejects"][why] += 1; continue
            keep.append(r)
            if len(keep) >= cfg.get("max_keep_per_source", 10**9):
                break
        st["kept"] = len(keep); st["filter_seconds"] = round(time.time() - t0)
        pools[src] = keep
        print(src, "read", st["read"], "kept", len(keep), dict(st["rejects"].most_common(6)), flush=True)
    tr, dv = open(os.path.join(out, "train.jsonl"), "w"), open(os.path.join(out, "dev.jsonl"), "w")
    rows_out = open(os.path.join(out, "rows_train.jsonl"), "w")
    tot = Counter()
    for src, keep in pools.items():
        st = man["sources"][src]; budget = st["budget_tokens"]; used = dev_n = 0
        for r in keep:
            ids, mask = R.render(r["messages"])
            is_dev = int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % 50 == 0
            line = json.dumps(dict(ids=ids, mask=mask, src=src, id=r["id"])) + "\n"
            if is_dev:
                if dev_n < cfg.get("dev_per_source", 64):
                    dv.write(line); dev_n += 1
                continue
            if used >= budget:
                break
            tr.write(line); rows_out.write(json.dumps(r, ensure_ascii=False) + "\n")
            used += len(ids); tot["tokens"] += len(ids); tot["sup"] += sum(mask); tot["rows"] += 1
        st.update(train_tokens=used, dev_rows=dev_n, shortfall_tokens=max(0, budget - used))
        st["rejects"] = dict(st["rejects"])
        print(src, "train tokens", used, "of", budget, "dev", dev_n, flush=True)
    man["totals"] = dict(tot)
    man["shortfalls"] = {s: v["shortfall_tokens"] for s, v in man["sources"].items() if v.get("shortfall_tokens") or v.get("missing")}
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1, default=str)
    print("total", dict(tot), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
