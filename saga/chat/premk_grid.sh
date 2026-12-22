#!/bin/bash
# Pre-build the soup-grid checkpoints on CPU while DPO v3m is evaluated (soup_grid.sh skips existing files). 2026-11-27
source /opt/saga_loop/code/env.sh
S=/opt/saga_chat; PY=/opt/omni-tide-20261102/.venv/bin/python; LG=$L/logs/soup_grid.log; G=$S/runs/grid; mkdir -p $G
ck() { case $1 in x24q) echo /opt/t18ev/final27/ckpt/x24q.f16.pt;; *) ls -t $S/runs/$1/step_*.pt 2>/dev/null | head -1;; esac; }
mk() {   # mk NAME A B ALPHA : ALPHA*A + (1-ALPHA)*B, written as a train_chat-style checkpoint
  [ -s $G/$1.pt ] && return
  CUDA_VISIBLE_DEVICES= taskset -c 86-171 $PY - "$(ck $2)" "$(ck $3)" $4 $G/$1.pt <<'PYS' >> $LG 2>&1
import sys, torch
a, b, al, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
A = torch.load(a, map_location='cpu', mmap=True, weights_only=False); B = torch.load(b, map_location='cpu', mmap=True, weights_only=False)
ma = A['model'] if 'model' in A else A; mb = B['model'] if 'model' in B else B
assert set(ma) == set(mb), (len(set(ma) ^ set(mb)), list(set(ma) ^ set(mb))[:5])
m = {k: ((al * v.float() + (1 - al) * mb[k].float()).to(v.dtype) if v.is_floating_point() else v) for k, v in ma.items()}
o = dict(A) if isinstance(A, dict) and 'model' in A else {}; o['model'] = m
torch.save(o, out); print('SOUP_WRITTEN', out, al)
PYS
}

for N in sft3_x24q dpo3m_x24q; do for P in tf_x24q_F3 x24q; do for A in 0.7 0.5; do
  c=g_${N%%_x24q}_${P/tf_x24q_/}_$A; mk $c $N $P $A &
done; done; wait; done
echo "$(date -u +%T) GRID prebuilt: $(ls $G | tr '\n' ' ')" >> $LG
