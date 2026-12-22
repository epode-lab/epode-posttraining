#!/usr/bin/env python3
"""sd_stage.py STEP WORK_DIR (A40, 2026-12-09): file plumbing between the checking steps of run_v3c2.sh (4 GPU shards).
  prep         sd_all.jsonl -> sd_indexed.jsonl (id per item), extract_in_S (tulu IF prompts), cand_greedy.jsonl (tulu greedy replies),
               fact_in_S (knowledge kinds: user message incl. its system prompt as context, reply)
  mid          if_greedy.jsonl -> judge_greedy_in_S (all smol-constraints replies + tulu prompts without a checkable constraint)
  resample_in  if_greedy.jsonl + judge_greedy_out_S -> resample_in.jsonl (failed tulu prompts with a spec + failed constraints prompts)
  post         resampled_S.jsonl -> cand_resampled.jsonl (tulu: candidates for if_check.py), judge_resampled_in_S (constraints: id#k)"""
import glob, json, os, sys
STEP, W = sys.argv[1:3]; NS = int(os.environ.get("NS", "4"))   # 12-10: 5 GPUs
KNOW = {"sd_magpie", "sd_pub_no_robots", "sd_systemchats", "sd_oasst2", "sd_everyday", "sd_notool"}
J = lambda p: [json.loads(l) for l in open(p)]


def write_sharded(name, rows):
    fs = [open(os.path.join(W, f"{name}_{s}.jsonl"), "w") for s in range(NS)]
    for i, r in enumerate(rows): fs[i % NS].write(json.dumps(r, ensure_ascii=False) + "\n")
    for f in fs: f.close()
    print(name, len(rows))


def user_text(prompt):
    s = [m["content"] for m in prompt if m["role"] == "system"]; u = prompt[-1]["content"]
    return (f"[System prompt of the conversation]\n{s[0]}\n\n[User]\n{u}") if s else u


if STEP == "prep":
    SD = []; n = {}
    for x in J(os.environ.get("SD_ALL", "/opt/tmp/chat_en/sd_all.jsonl")):
        k = x["kind"]; n[k] = n.get(k, 0) + 1
        SD.append(dict(id=f"{k}-{n[k]}", kind=k, prompt=x["messages"][:-1], reply=x["messages"][-1]["content"], how=x.get("how")))
    with open(os.path.join(W, "sd_indexed.jsonl"), "w") as f:
        for x in SD: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    tif = [x for x in SD if x["kind"] == "sd_tulu_if"]
    write_sharded("extract_in", [dict(id=x["id"], prompt=x["prompt"][-1]["content"]) for x in tif])
    with open(os.path.join(W, "cand_greedy.jsonl"), "w") as f:
        for x in tif: f.write(json.dumps(dict(id=x["id"], prompt=x["prompt"][-1]["content"], cands=[x["reply"]]), ensure_ascii=False) + "\n")
    write_sharded("fact_in", [dict(id=x["id"], prompt=user_text(x["prompt"]), reply=x["reply"]) for x in SD if x["kind"] in KNOW])
    print("counts", {k: v for k, v in n.items()})
elif STEP == "mid":
    SD = {x["id"]: x for x in J(os.path.join(W, "sd_indexed.jsonl"))}
    unc = [r["id"] for r in J(os.path.join(W, "if_greedy.jsonl")) if r["status"] == "unchecked"]
    rows = [dict(id=i, prompt=user_text(x["prompt"]), reply=x["reply"]) for i, x in SD.items() if x["kind"] == "sd_constraints"]
    rows += [dict(id=i, prompt=user_text(SD[i]["prompt"]), reply=SD[i]["reply"]) for i in unc]
    write_sharded("judge_greedy_in", rows)
elif STEP == "resample_in":
    SD = {x["id"]: x for x in J(os.path.join(W, "sd_indexed.jsonl"))}
    fail = [r["id"] for r in J(os.path.join(W, "if_greedy.jsonl")) if r["status"] == "fail"]
    jg = {}
    for f in glob.glob(os.path.join(W, "judge_greedy_out_*.jsonl")):
        for r in J(f): jg[r["id"]] = r.get("pass")
    fail += [i for i, x in SD.items() if x["kind"] == "sd_constraints" and not jg.get(i)]
    with open(os.path.join(W, "resample_in.jsonl"), "w") as f:
        for i in fail: f.write(json.dumps(dict(id=i, messages=SD[i]["prompt"]), ensure_ascii=False) + "\n")
    print("resample_in", len(fail))
elif STEP == "post":
    SD = {x["id"]: x for x in J(os.path.join(W, "sd_indexed.jsonl"))}; R = []
    for f in sorted(glob.glob(os.path.join(W, "resampled_*.jsonl"))): R += J(f)
    with open(os.path.join(W, "cand_resampled.jsonl"), "w") as f:
        for r in R:
            if SD[r["id"]]["kind"] == "sd_tulu_if" and r["cands"]:
                f.write(json.dumps(dict(id=r["id"], prompt=SD[r["id"]]["prompt"][-1]["content"], cands=r["cands"]), ensure_ascii=False) + "\n")
    write_sharded("judge_resampled_in", [dict(id=f"{r['id']}#{k}", prompt=user_text(SD[r["id"]]["prompt"]), reply=c)
                                         for r in R if SD[r["id"]]["kind"] == "sd_constraints" for k, c in enumerate(r["cands"][:2])])
