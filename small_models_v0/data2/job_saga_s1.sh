# Saga 7B S1: general bilingual chat / instruction SFT from x24q with chat-token init (Canto S1 recipe, same source mix).
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
MX=/opt/epode_data2/mix/s1_saga
[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX/pack && mkdir -p $MX && $PYO $C/mixpack.py --kind saga7b --train /opt/epode_data2/mix/s1_verse/src/train.jsonl --val /opt/epode_data2/mix/s1_verse/src/val.jsonl --out $MX/pack --name s1_saga)
R=/opt/epode_runs/s1_saga_ri_lr${LR:-2e-5}
$PYO $C/run_sft.py --kind saga7b --init /opt/epode_runs/init/saga_base_ri.pt --orig-hf /opt/epode_runs/init/saga_base_hf --data $MX/pack/pack --out $R --run-id s1_saga_ri_lr${LR:-2e-5} --loss-tokens 60000000 --lr ${LR:-2e-5} --emb-lr ${LR:-2e-5} --rows-per-step 48 --micro ${MICRO:-2}
for f in modeling_epode.py configuration_epode.py; do cp /opt/epode_runs/init/saga_base_hf/$f $R/hf/; done
$PYO $E/run_eval.py --name s1_saga_ri_lr${LR:-2e-5} --engine epode --kind saga7b --model $R/hf
LL_MEM_GB=80 $PYO $E/loglik.py --name s1_saga_ri_lr${LR:-2e-5} --kind saga7b --model $R/hf
