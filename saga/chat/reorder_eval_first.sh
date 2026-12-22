#!/bin/bash
# Reordered again (2026-11-27 ~09:00: when E2's trainer has finished, its two candidates (final, 1/2 x24q
# soup) are evaluated first -- both at once to keep the GPU full -- then the special-token test (tokfix_x24q.sh), then
# en_cpt_rest.sh (skips E2's evals because their summaries exist; trains / evaluates E3; decision).
source /opt/saga_loop/code/env.sh
LG=$L/logs/en_cpt.log; FIN=$L/runs/encpt_E2/step_0000400.pt; E=$L/runs/encpt_E2_eval; say() { echo "$(date -u +%T) ENCPT $*" >> $LG; }
until [ -s $FIN ] && ! pgrep -f "train_text13_experiment.py.*encpt_E2" > /dev/null; do sleep 20; done
say "E2 trained -> evaluating E2 first, then the special-token test, then E3"
mkdir -p $E; cd $ROOT
[ -s $E/soup.f16.pt ] || CUDA_VISIBLE_DEVICES= $PY_TRAIN - "$FIN" "$E" <<'PY'
import sys, torch
src, E = sys.argv[1:]
sd = torch.load(src, map_location='cpu', mmap=True, weights_only=False)['model']
x = torch.load('/opt/t18ev/final27/ckpt/x24q.f16.pt', map_location='cpu', mmap=True, weights_only=False)
cfg = x.get('cfg')
fin = {k: (v.to(torch.float16) if v.is_floating_point() and v.dim() >= 2 else v.clone()) for k, v in sd.items()}
torch.save(dict(model=fin, cfg=cfg, step='encpt_final'), f'{E}/final.f16.pt')
soup = {k: ((0.5 * v.float() + 0.5 * x['model'][k].float()).to(fin[k].dtype) if v.is_floating_point() else v) for k, v in fin.items()}
torch.save(dict(model=soup, cfg=cfg, step='encpt_soup_half_x24q'), f'{E}/soup.f16.pt')
print('CANDIDATES_WRITTEN', len(fin))
PY
for C in final soup; do bash $L/code/ev_base.sh encpt_E2_$C $E/$C.f16.pt 0 > $L/logs/evbase_encpt_E2_$C.log 2>&1 & sleep 90; done
wait
for C in final soup; do
  python3 - $L/eval/base_encpt_E2_$C <<'PY2'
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
  say "EVAL encpt_E2_$C $(tr -d '\n ' < $L/eval/base_encpt_E2_$C/summary.json | cut -c1-400)"
  python3 $L/code/nonreg.py base_encpt_E2_$C base_x24q_ref > $L/logs/nonreg_encpt_E2_$C.log 2>&1; say "NONREG encpt_E2_$C: $(tail -1 $L/logs/nonreg_encpt_E2_$C.log | cut -c1-300)"
done
bash $L/code/tokfix_x24q.sh > $L/logs/tokfix_x24q.nohup 2>&1
exec bash $L/code/en_cpt_rest.sh
