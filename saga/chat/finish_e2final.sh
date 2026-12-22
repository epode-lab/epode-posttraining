#!/bin/bash
# finish E2_final's eval after its MATH part was restarted with more KV memory (09:10): wait for the 5 parts + mc, merge the part
# summaries, write summary.json with ev_base.sh, add he_pass_only and flatten as en_cpt.sh does, log the EVAL line.
source /opt/saga_loop/code/env.sh; O=$L/eval/base_encpt_E2_final; CK=$L/runs/encpt_E2_eval/final.f16.pt
until [ $(ls $O/gen/p*/summary.json 2>/dev/null | wc -l) -ge 5 ] && [ -f $O/mc.json ]; do sleep 20; done
python3 - $O/gen <<'PY'
import json, glob, sys
d = sys.argv[1]; m = {}
for f in sorted(glob.glob(f'{d}/p*/summary.json')): m.update(json.load(open(f)))
json.dump(m, open(f'{d}/summary.json', 'w'), indent=1); print('MERGED', list(m))
PY
bash $L/code/ev_base.sh encpt_E2_final $CK 0 > $L/logs/evfast_encpt_E2_final.log 2>&1
python3 - $O <<'PY2'
import json, sys, glob
O = sys.argv[1]; s = json.load(open(f'{O}/summary.json'))
f = (glob.glob(f'{O}/gen/**/humaneval.samples.jsonl', recursive=True) + [None])[0]
if f:
    def comp(x):
        v = x['resps']; v = json.loads(v) if isinstance(v, str) else v
        while isinstance(v, list): v = v[0]
        return str(v)
    r = [json.loads(l) for l in open(f)]; s['he_pass_only'] = sum(comp(x).strip() == 'pass' for x in r)
for k, v in list(s.items()):
    if isinstance(v, dict): s[k] = v.get('acc_norm', v.get('acc'))
json.dump(s, open(f'{O}/summary.json', 'w'), indent=1)
PY2
echo "$(date -u +%T) ENCPT EVAL encpt_E2_final $(tr -d '\n ' < $O/summary.json | cut -c1-420)" >> $L/logs/en_cpt.log
