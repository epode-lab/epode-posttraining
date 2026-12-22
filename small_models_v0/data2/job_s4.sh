# Note/Verse S4 math/code repair: SFT from the APO model on verified 30B-Instruct math/code + replay (S2 mix, behaviour, IF).
# usage: job_s4.sh MODEL KIND TOTAL LR INIT_RUN
set -e
M=$1; K=$2; TOT=$3; LR=$4; INIT=$5
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
W=/opt/epode_runs/$INIT/hf; MX=/opt/epode_data2/mix/s4_$M
[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX && S2_SRC=/opt/epode_data2/mix/s2_$M/src/train.jsonl $PYO $C/select_canto_s3.py $TOT $MX/src && $PYO $C/mixpack.py --train $MX/src/train.jsonl --val $MX/src/val.jsonl --out $MX/pack --name s4_$M)
R=/opt/epode_runs/s4_${M}_lr$LR
$PYO $C/run_sft.py --kind $K --init $W/model.safetensors --orig-hf $W --data $MX/pack/pack --out $R --run-id s4_${M}_lr$LR --loss-tokens $TOT --lr $LR --emb-lr $LR
$PYO $E/run_eval.py --name s4_${M}_lr$LR --engine epode --kind $K --model $R/hf
