"""build_teacher_tasks.py CONFIG.json — choose the prompts the teacher will answer (Note v1 data).

Per source: conversation order ok, every user turn 3..max_user tokens, no broken text / placeholders, prompt-level exact and
near dedup (MinHash 0.85 on the user turns, across sources), benchmark decontamination of the whole original conversation,
magpie: quality good/excellent only. Math rows carry a gold answer (OpenMathInstruct-2 expected_answer, GSM8K answer,
NuminaMath's own final boxed answer). Then N prompts per source in a seeded random order.
Writes OUT/tasks.jsonl (normalized rows) and OUT/TASKS_MANIFEST.json.
"""
import hashlib, json, os, random, re, sys, unicodedata
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_render import Renderer
from decontam import Index
from filters import order_ok, PLACEHOLDER, BOILER
from build_mix import last_boxed


def main(cfg_path):
    cfg = json.load(open(cfg_path)); out = cfg["out"]; os.makedirs(out, exist_ok=True)
    R = Renderer(cfg["tokenizer"]); idx = Index.load(cfg["decontam_index"]); rnd = random.Random(cfg.get("seed", 1220))
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=0.85, num_perm=128); seen = set()
    man = dict(config=cfg, sources={}); f = open(os.path.join(out, "tasks.jsonl"), "w")
    for src, n in cfg["per_source"].items():
        p = os.path.join(cfg["raw_dir"], f"{src}.jsonl"); st = Counter()
        if not os.path.exists(p):
            man["sources"][src] = dict(missing=True); continue
        rows = [json.loads(l) for l in open(p)]; rnd.shuffle(rows); k = 0
        for r in rows:
            if k >= n:
                break
            st["read"] += 1; msgs = r["messages"]
            if not order_ok(msgs):
                st["order"] += 1; continue
            users = [m["content"] for m in msgs if m["role"] == "user"]
            if src == "magpie" and r.get("meta", {}).get("quality") not in ("good", "excellent"):
                st["magpie_quality"] += 1; continue
            if any(len(R.enc(u)) < 3 or len(R.enc(u)) > cfg["max_user"] for u in users):
                st["user_len"] += 1; continue
            if any("\ufffd" in u or PLACEHOLDER.search(u) or BOILER.search(u) for u in users):
                st["bad_text"] += 1; continue
            key = hashlib.sha256(re.sub(r"\s+", " ", unicodedata.normalize("NFC", "\n".join(users))).lower().encode()).hexdigest()
            if key in seen:
                st["dup_exact"] += 1; continue
            seen.add(key)
            mh = MinHash(num_perm=128); w = " ".join(users).lower().split()
            for i in range(max(1, len(w) - 4)):
                mh.update(" ".join(w[i:i + 5]).encode())
            if lsh.query(mh):
                st["dup_near"] += 1; continue
            lsh.insert(r["id"], mh)
            if idx.hits("\n".join(m["content"] for m in msgs)):
                st["contaminated"] += 1; continue
            if r["domain"] == "math":
                gold = r.get("answer") if r.get("answer") is not None else last_boxed(msgs[-1]["content"])
                if not gold:
                    st["no_gold"] += 1; continue
                r["answer"] = str(gold)
            r["messages"] = [m for m in msgs if m["role"] != "assistant"] if len(users) == 1 else msgs
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); k += 1
        st["kept"] = k; man["sources"][src] = dict(st)
        print(src, dict(st), flush=True)
    json.dump(man, open(os.path.join(out, "TASKS_MANIFEST.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
