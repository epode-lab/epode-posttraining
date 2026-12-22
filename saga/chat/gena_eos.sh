#!/bin/bash
# Re-run the generation benchmarks of the special-token variants with END (id 9) as a stop token too (2026-11-27). The harness
# stopped only at EOT (id 0); models whose END row is trained emit END after a finished function, generation ran on into junk
# ("// Time complexity ...") and HumanEval failed (F3: 21.95 -> 35.98 with EOS 0,9). Same specs as the v2 evaluation; rows are
# re-written with the new gen metrics after chat_tokfix.sh has written its own rows (TOKFIX_DONE). Writes GENA_EOS_DONE.
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; LG=$L/logs/gena_eos.log; export FASTMC_ENGINE=/opt/t18ev/fused HF_ALLOW_CODE_EVAL=1; cd $ROOT
for n in tf_x24q_F1 tf_x24q_F2 tf_x24q_F3; do
  ck=$(ls -t $S/runs/$n/step_*.pt | head -1)
  EPODE_EOS=0,9 EPODE_FAST_GEN=1 $PY_TRAIN /opt/t18ev/fulleval7b.py --ckpt $ck --out $S/eval/$n/genA_eos --mem-frac 0.10 \
    --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $S/eval/$n/genA_eos.log 2>&1 &
  sleep 30
done
wait
until grep -q TOKFIX_DONE $L/logs/chat_tokfix.log; do sleep 30; done
python3 - <<'PY' >> $LG
import json, os
S = '/opt/saga_chat/eval'; rows = {}
for l in open(f'{S}/rows.jsonl'):
    r = json.loads(l); rows[r['name']] = r
with open(f'{S}/rows.jsonl', 'a') as fo:
    for n in ('tf_x24q_F1', 'tf_x24q_F2', 'tf_x24q_F3'):
        row = dict(rows.get(n, {'name': n}))
        for t, k, nm in (('gsm8k_cot', 'exact_match,strict-match', 'gsm8k'), ('humaneval', 'pass@1,create_test', 'humaneval'),
                         ('humaneval_plus', 'pass@1,create_test', 'humaneval_plus'), ('mbpp', 'pass_at_1,none', 'mbpp'), ('mbpp_plus', 'pass_at_1,none', 'mbpp_plus')):
            p = f'{S}/{n}/genA_eos/{t}.json'
            if os.path.exists(p): row[nm] = round(100 * json.load(open(p))['results'][t][k], 2)
        row['gen_eos'] = '0,9'; fo.write(json.dumps(row) + '\n'); print('ROW_EOS', json.dumps(row))
PY
echo "$(date -u +%T) GENA_EOS_DONE" >> $LG
