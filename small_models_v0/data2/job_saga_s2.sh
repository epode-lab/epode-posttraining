# Saga 7B S2: Canto S2 recipe (same source mix: /opt/epode_data2/mix/s2_canto/src), init = S1 final state.
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
MX=/opt/epode_data2/mix/s2_saga
[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX/pack && mkdir -p $MX && $PYO $C/mixpack.py --kind saga7b --train /opt/epode_data2/mix/s2_canto/src/train.jsonl --val /opt/epode_data2/mix/s2_canto/src/val.jsonl --out $MX/pack --name s2_saga)
PRV=/opt/epode_runs/s1_saga_ri_lr2e-5
until [ -f $PRV/hf/model.safetensors ]; do sleep 60; done
INIT=$(python3 -c "import json; print(json.load(open('$PRV/LATEST.json'))['path'])")
R=/opt/epode_runs/s2_saga_lr1.5e-5
$PYO $C/run_sft.py --kind saga7b --init $INIT --orig-hf /opt/epode_runs/init/saga_base_hf --data $MX/pack/pack --out $R --run-id s2_saga_lr1.5e-5 --loss-tokens 125000000 --lr 1.5e-5 --emb-lr 1.5e-5 --rows-per-step 48 --micro 2
for f in modeling_epode.py configuration_epode.py; do cp /opt/epode_runs/init/saga_base_hf/$f $R/hf/; done
$PYO $E/run_eval.py --name s2_saga_lr1.5e-5 --engine epode --kind saga7b --model $R/hf
LL_MEM_GB=80 $PYO $E/loglik.py --name s2_saga_lr1.5e-5 --kind saga7b --model $R/hf
