"""IFEval-checker verification of N3 replies (2026-11-27, /opt/vllm-venv): every constraint listed on the item
(instruction_id_list / kwargs, checked against the LAST user turn and the LAST assistant reply) must pass. Items without
constraints pass through. usage: verify_n3.py IN OUT      prints VERIFY_N3 {kind: kept/total, top failures}"""
import json, sys
from collections import Counter
from lm_eval.tasks.ifeval import instructions_registry as IR
IN, OUT = sys.argv[1:]; tot, kept, fails = Counter(), Counter(), Counter()
with open(OUT, 'w') as fo:
    for l in open(IN):
        r = json.loads(l); k = r['kind']; tot[k] += 1
        u = [m['content'] for m in r['messages'] if m['role'] == 'user'][-1]; a = r['messages'][-1]['content']; ok = True
        for iid, kw in zip(r.get('instruction_id_list', []), r.get('kwargs', [])):
            inst = IR.INSTRUCTION_DICT[iid](iid); inst.build_description(**{x: v for x, v in (kw or {}).items() if v is not None})
            ar = inst.get_instruction_args()
            if ar and 'prompt' in ar: inst.build_description(prompt=u)
            if not (a.strip() and inst.check_following(a)): ok = False; fails[iid] += 1; break
        if ok: fo.write(l); kept[k] += 1
print('VERIFY_N3', json.dumps({k: f'{kept[k]}/{tot[k]}' for k in tot}), json.dumps(dict(fails.most_common(10))), flush=True)
