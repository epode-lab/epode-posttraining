# P0 judge only (answers already generated), started once the GPU has >= 90 GiB free (the judge needs ~80 GiB).
# usage: job_judgewait.sh NAME
N=$1
until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 92000 ]; do sleep 60; done
JUDGE_UTIL=0.30 JUDGE_KV_GB=40 /opt/omni-tide-20261102/.venv/bin/python /opt/epode_ev2/code/ev2/p0suite.py judge $N
