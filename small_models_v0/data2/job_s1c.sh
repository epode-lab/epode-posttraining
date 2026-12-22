# usage: job_s1.sh MODEL(note|verse) KIND TOTAL LR
set -e
M=$1; K=$2; TOT=$3; LR=$4
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; W=/opt/epode_runs/init/${M}_roleinit
until [ -f /opt/epode_data2/behavior/behavior_v1.jsonl ]; do sleep 30; done
MX=/opt/epode_data2/mix/s1_$M; mkdir -p /opt/epode_data2/mix
flock /opt/epode_data2/mix/s1_$M.lock bash -c "[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX/pack && $PYO $C/select_stage1.py s1_$M $TOT $MX/src && $PYO $C/mixpack.py --train $MX/src/train.jsonl --val $MX/src/val.jsonl --out $MX/pack --name s1_$M)"
R=/opt/epode_runs/s1_${M}_ri_lr$LR
$PYO $C/run_sft.py --kind $K --init $W/model.safetensors --orig-hf $W --data $MX/pack/pack --out $R --run-id s1_${M}_ri_lr$LR --loss-tokens $TOT --lr $LR --emb-lr $LR
$PYO $E/run_eval.py --name s1_${M}_ri_lr$LR --engine epode --kind $K --model $R/hf
$PYO $E/loglik.py --name s1_${M}_ri_lr$LR --kind $K --model $R/hf
