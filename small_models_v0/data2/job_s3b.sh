# usage: job_s3.sh MODEL KIND TOTAL LR INIT_RUN
set -e
M=$1; K=$2; TOT=$3; LR=$4; INIT=$5
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
until [ -f /opt/epode_data2/ifgen_verified.jsonl ] && [ -f /opt/epode_runs/$INIT/hf/model.safetensors ]; do sleep 30; done
W=/opt/epode_runs/$INIT/hf; MX=/opt/epode_data2/mix/s3b_$M; mkdir -p /opt/epode_data2/mix
flock /opt/epode_data2/mix/s3b_$M.lock bash -c "[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX/pack && $PYO $C/select_stage3.py $M $TOT $MX/src && $PYO $C/mixpack.py --train $MX/src/train.jsonl --val $MX/src/val.jsonl --out $MX/pack --name s3b_$M)"
R=/opt/epode_runs/s3b_${M}_lr$LR
$PYO $C/run_sft.py --kind $K --init $W/model.safetensors --orig-hf $W --data $MX/pack/pack --out $R --run-id s3b_${M}_lr$LR --loss-tokens $TOT --lr $LR --emb-lr $LR
$PYO $E/run_eval.py --name s3b_${M}_lr$LR --engine epode --kind $K --model $R/hf
$PYO $E/loglik.py --name s3b_${M}_lr$LR --kind $K --model $R/hf
