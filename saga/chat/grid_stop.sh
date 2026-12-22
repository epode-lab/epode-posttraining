#!/bin/bash
# Stop the soup grid early (2026-11-27: the last two candidates (DPO v3m + x24q) are skipped -- x24q
# soups of SFT v3 already lost IFEval (57.9 -> 50.3 / 38.3) -- so N4 generation can take the GPU now. Kills the grid driver and its
# running evaluation processes by PID (own processes only), runs the grid pick on the scored candidates, writes GRID_DONE.
L=/opt/saga_loop; LG=$L/logs/soup_grid.log
for p in $(ps -eo pid,args | grep -E "^ *[0-9]+ bash soup_grid.sh" | awk '{print $1}'); do kill $p; done
sleep 2
for p in $(ps -eo pid,args | grep -E "g_dpo3m_x24q" | grep -v grep | awk '{print $1}'); do kill $p; done
sleep 10
for e in $(ps -eo pid,ppid,args | awk '$2==1 && /VLLM::EngineCore/ {print $1}'); do kill $e; done
echo "$(date -u +%T) GRID stopped early: g_dpo3m_x24q_* skipped (x24q soups lose IFEval); pick on scored candidates" >> $LG
python3 - <<'PYD' >> $LG
import json
rows = {}
for l in open('/opt/saga_chat/eval/rows.jsonl'):
    r = json.loads(l); rows[r['name']] = r
ref = {k: max(rows[n].get(k, -1) for n in ('tf_x24q_F3', 'dpo2', 'sft3_x24q') if n in rows) for k in ('avg8', 'mmlu', 'mmlu_pro', 'gsm8k', 'humaneval', 'humaneval_plus', 'mbpp', 'mbpp_plus')}
TOL = dict(avg8=0.3, mmlu=0.3, mmlu_pro=0.5, gsm8k=1.5, humaneval=2, humaneval_plus=2, mbpp=2, mbpp_plus=2)
c = [n for n in rows if n.startswith('g_') or n in ('sft3_x24q', 'dpo3m_x24q', 'tf_x24q_F3')]
ok = [n for n in c if all(rows[n].get(k, -1) >= ref[k] - TOL[k] for k in TOL)]
score = lambda n: rows[n].get('prompt_level_strict_acc', 0) + 0.5 * rows[n].get('inst_level_strict_acc', 0)
best = max(ok, key=score) if ok else max(c, key=lambda n: sum(rows[n].get(k, 0) for k in TOL) + score(n))
print('GRID_REF', json.dumps(ref)); print('GRID_PASS', ok)
for n in sorted(c): print('GRID_ROW', json.dumps({k: rows[n].get(k) for k in ['name'] + list(TOL) + ['prompt_level_strict_acc', 'inst_level_strict_acc']}))
open('/opt/saga_loop/soup_grid_decision.txt', 'w').write(best + '\n'); print('GRID_DECISION', best, 'passes_all' if ok else 'NONE_PASSES_best_aggregate')
PYD
echo "$(date -u +%T) GRID GRID_DONE" >> $LG
