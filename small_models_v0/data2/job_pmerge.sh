# usage: job_pmerge.sh KIND IF_HF BASE_HF NAME MODE
set -e
K=$1; IFD=$2; BD=$3; NAME=$4; MODE=$5
PYO=/opt/omni-tide-20261102/.venv/bin/python; E=/opt/epode_ev2/code/ev2; O=/opt/epode_runs/$NAME
case $K in canto3b) EB=96;; *) EB=128;; esac
[ -f $O/model.safetensors ] || $PYO /opt/epode_data2/code/data2/pmerge.py $IFD $BD $O $MODE
$PYO $E/run_eval.py --name $NAME --engine epode --kind $K --model $O --batch $EB --tasks ifeval,chat_open,gsm8k,math500,humanevalplus,mbppplus
