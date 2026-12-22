# usage: job_merge.sh KIND TUNED_RUN BASE_HF ALPHA
set -e
K=$1; T=$2; B=$3; A=$4
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
N=merge_${T}_a$A; O=/opt/epode_runs/$N
[ -f $O/model.safetensors ] || $PYO $C/merge.py /opt/epode_runs/$T/hf $B $A $O
$PYO $E/loglik.py --name $N --kind $K --model $O ${LL_BATCH:+--batch $LL_BATCH}
$PYO $E/run_eval.py --name $N --engine epode --kind $K --model $O --tasks ${MTASKS:-chat_open,mtc,ifeval}
