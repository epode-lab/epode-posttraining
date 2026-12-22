#!/usr/bin/env python3
"""if_check.py SPEC_JSONL CAND_JSONL OUT_JSONL (A40, 2026-12-09): verify instruction-following replies with lm-eval's IFEval checker.
SPEC_JSONL: qwen_tasks.py extract output {"id", "spec"}; CAND_JSONL: {"id", "prompt", "cands": [reply, ...]} (greedy first).
A spec entry is used only if its instruction id exists in the IFEval registry and its kwargs build; a prompt with no usable entry is
"unchecked" (left to the Qwen judge). OUT: {"id", "status": "pass" | "fail" | "unchecked", "reply": first passing candidate | null,
"n_checks", "first_fail"}. Strict IFEval semantics (no loose variants)."""
import json, sys
from lm_eval.tasks.ifeval import instructions_registry as R
from lm_eval.tasks.ifeval import utils as U
SPEC, CAND, OUT = sys.argv[1:4]
spec = {}
for l in open(SPEC):
    r = json.loads(l); spec[r["id"]] = r["spec"]


def usable(prompt, entries):
    ids, kws = [], []
    for e in entries or []:
        if not isinstance(e, dict) or e.get("id") not in R.INSTRUCTION_DICT: continue
        kw = {k: v for k, v in (e.get("kwargs") or {}).items() if v not in (None, "", [])}
        try:
            ins = R.INSTRUCTION_DICT[e["id"]](e["id"]); ins.build_description(**kw)
            if e["id"] == "combination:repeat_prompt" and not kw.get("prompt_to_repeat"): continue
        except Exception:
            continue
        if e["id"] in ids: continue                      # IFEval inputs never repeat an id; keep the first
        ids.append(e["id"]); kws.append(kw)
    return dict(key=0, prompt=prompt, instruction_id_list=ids, kwargs=kws) if ids else None


st = {"pass": 0, "fail": 0, "unchecked": 0}
with open(OUT, "w") as f:
    for l in open(CAND):
        r = json.loads(l); d = usable(r["prompt"], spec.get(r["id"]))
        if d is None:
            rec = dict(id=r["id"], status="unchecked", reply=None, n_checks=0)
        else:
            ok, ff = None, None
            for c in r["cands"]:
                try: s = U.process_results(d, [c])
                except Exception: continue
                if s["prompt_level_strict_acc"]: ok = c; break
                if ff is None: ff = [i for i, v in zip(d["instruction_id_list"], s["inst_level_strict_acc"]) if not v]
            rec = dict(id=r["id"], status="pass" if ok else "fail", reply=ok, n_checks=len(d["instruction_id_list"]), first_fail=ff)
        st[rec["status"]] += 1; f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("IF_CHECK", json.dumps(st), flush=True)
