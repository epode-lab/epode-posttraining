mkdir -p /dev/shm/hfx /dev/shm/grid
until grep -q CODER3_DONE $L/logs/coder3.log 2>/dev/null; do sleep 30; done
R_=$S/runs
# name | checkpoint:weight,... | chat suites?
SOUPS="g_dpo3m6_chat3_4|$R_/dpo3m_x24q/step_000090.pt:0.6,$R_/chat3_x24q/step_000108.pt:0.4|chat
g3_dpo3m_chat2_chat3|$R_/dpo3m_x24q/step_000090.pt:0.34,$R_/chat2_x24q/step_000111.pt:0.33,$R_/chat3_x24q/step_000108.pt:0.33|chat
g_coder2_F3_0.5|$R_/coder2_x24q/step_000170.pt:0.5,$R_/tf_x24q_F3/step_000180.pt:0.5|code"
mapfile -t SL <<< "$SOUPS"   # array, not a pipe: commands in the loop must not be able to eat the list from stdin
for line in "${SL[@]}"; do
  IFS='|' read -r n spec kind <<< "$line"
  out=/dev/shm/grid/$n.pt
  [ -s $out ] || CUDA_VISIBLE_DEVICES= taskset -c 86-171 $PY - "$spec" $out <<'PYS'
import sys, torch
spec, out = sys.argv[1], sys.argv[2]
parts = [(p.rsplit(':', 1)[0], float(p.rsplit(':', 1)[1])) for p in spec.split(',')]
acc, first = None, None
for path, w in parts:
    C = torch.load(path, map_location='cpu', mmap=True, weights_only=False); m = C['model'] if 'model' in C else C
    if first is None: first = C
    if acc is None: acc = {k: (w * v.float() if v.is_floating_point() else v) for k, v in m.items()}
    else:
        for k, v in m.items():
            if v.is_floating_point(): acc[k] += w * v.float()
fm = first['model'] if 'model' in first else first
m = {k: (acc[k].to(fm[k].dtype) if fm[k].is_floating_point() else fm[k]) for k in fm}
o = dict(first); o['model'] = m; torch.save(o, out); print('SOUP_WRITTEN', out, parts)
PYS
  say "soup $n written ($spec)"
  EVAL_A $n $out; EVAL_B $n; GSMC $n
  if [ "$kind" = chat ]; then
    cd $RC; PYTHONPATH=$S/vplug $VP chat_eval.py gen $n /dev/shm/hfx/$n --epode saga7b --util 0.5 2>&1 | grep CHAT_GEN >> $LG
    /opt/vllm-q38b-venv/bin/python chat_eval.py score $n --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
    /opt/vllm-q38b-venv/bin/python chat_eval.py judge $n dpo3m_x24q --judge $J --util 0.6 2>&1 | grep CHAT_PAIR | cut -c1-800 >> $LG
  fi
done
say SOUP2_DONE
