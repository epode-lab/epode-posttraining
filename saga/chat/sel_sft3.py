"""Reward-model selection of the SFT v3 distillation rows (2026-11-27). Every decontaminated row (v5_distill_<task>.clean.jsonl) is
scored by Skywork-Reward-V2-Llama-3.1-8B through rm_server.py (POST /score); per task the bottom DROP share is removed and the
best rows are kept up to the task cap (answers were already program-checked; the RM picks the clearest, most helpful ones).
Writes v5_distill_<task>.sel.jsonl (with 'rm'). usage: sel_sft3.py [URL]     prints SEL_SFT3 {task: kept/total, rm cut}"""
import json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = sys.argv[1] if len(sys.argv) > 1 else 'http://<POD_IP>:8300/score'
D = '/opt/saga_chat/data/mix'; DROP = 0.3
CAPS = dict(math_worked=30000, code_kod=20000, code_sol=6800, if_follow=25000, multistep=8000, sem_nli=8000)
# 2026-11-27: + the self-contained items of the multi-item distillation docs (split_items.py; RM-scored samples of 1.5x the cap)
CAPS.update(items_qa=30000, items_daily=20000, items_cs=10000, items_scimcq=25000, items_logic=14000)


def score(batch):
    req = urllib.request.Request(URL, data=json.dumps(dict(convs=[r['messages'] for r in batch])).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=3600).read())['scores']


res = {}
for t, cap in CAPS.items():
    if os.path.exists(f'{D}/v5_distill_{t}.sel.jsonl'): print('SEL', t, 'exists, skipped', flush=True); continue
    rows = [json.loads(l) for l in open(f'{D}/v5_distill_{t}.clean.jsonl')]
    bs = [rows[i:i + 64] for i in range(0, len(rows), 64)]
    with ThreadPoolExecutor(16) as ex:
        for b, s in zip(bs, ex.map(score, bs)):
            for r, v in zip(b, s): r['rm'] = round(float(v), 3)
    rows.sort(key=lambda r: -r['rm']); n = min(cap, int(len(rows) * (1 - DROP)))
    with open(f'{D}/v5_distill_{t}.sel.jsonl', 'w') as fo:
        for r in rows[:n]: fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    res[t] = f'{n}/{len(rows)} rm>={rows[n - 1]["rm"] if n else None}'; print('SEL', t, res[t], flush=True)
print('SEL_SFT3', json.dumps(res))
