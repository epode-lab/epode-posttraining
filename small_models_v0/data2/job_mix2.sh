# usage: job_mix.sh KIND TUNED_RUN OTHER_RUN ALPHA   (theta = a*tuned + (1-a)*other, both fine-tuned runs)
set -e
K=$1; T=$2; S=$3; A=$4
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
N=mix_${T}__${S}_a$A; O=/opt/epode_runs/$N
[ -f $O/model.safetensors ] || $PYO $C/merge.py /opt/epode_runs/$T/hf /opt/epode_runs/$S/hf $A $O
$PYO $E/run_eval.py --name $N --engine epode --kind $K --model $O --batch ${EB:-128} --tasks ${MTASKS:-chat_open,mtc,ifeval,multiif}
