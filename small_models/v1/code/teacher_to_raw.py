"""teacher_to_raw.py TEACHER_OUT.jsonl OUT_RAW_DIR SRC_RAW_DIR — turn teacher answers into per-source raw files for build_mix.py.

Keeps a conversation only if every teacher turn finished on its own (finish_reason "stop", not cut by the length limit) and,
for Chinese prompts, every reply is mostly Chinese. The teacher conversation replaces the original one; source, domain, gold
answer and metadata are kept, so build_mix.py applies the same filters, dedup, decontamination, math answer check (teacher's
final \\boxed{} against the gold answer), code syntax check, dev split and token budgets as for the original data.
"""
import json, os, re, shutil, sys
from collections import Counter

CJK = re.compile(r"[\u4e00-\u9fff]")


def main(inp, out, src_raw):
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(src_raw, "REVISIONS.json"), out)
    files, st = {}, Counter()
    for line in open(inp):
        r = json.loads(line); t = r.get("teacher")
        src = r["id"].rsplit("_", 1)[0]
        if not t or any(f != "stop" for f in t["finish"]):
            st[src + ":not_stopped"] += 1; continue
        replies = [m["content"] for m in t["messages"] if m["role"] == "assistant"]
        if any(not x.strip() for x in replies):
            st[src + ":empty"] += 1; continue
        if r.get("language") == "zh" and any(len(CJK.findall(x)) < 0.3 * max(1, len(re.sub(r"\s", "", x))) for x in replies):
            st[src + ":not_chinese"] += 1; continue
        sysm = [m for m in r["messages"] if m["role"] == "system"]
        r["messages"] = sysm + t["messages"]
        r["meta"] = dict(r.get("meta") or {}, teacher=t["model"], teacher_out_tokens=t["out_tokens"])
        r.pop("teacher")
        if src not in files:
            files[src] = open(os.path.join(out, f"{src}.jsonl"), "w")
        files[src].write(json.dumps(r, ensure_ascii=False) + "\n"); st[src + ":kept"] += 1
    for f in files.values():
        f.close()
    json.dump(dict(st), open(os.path.join(out, "TEACHER_TO_RAW.json"), "w"), indent=1)
    print(dict(sorted(st.items())))


if __name__ == "__main__":
    main(*sys.argv[1:4])
