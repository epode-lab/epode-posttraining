# Canto attention-only IF training: the round-1 IF pairs, only attention weights trained (experts / shared FFN / embeddings
# frozen), to keep the maths / code knowledge that partial merges suggest lives in the experts.
# usage: job_attnonly.sh NAME REGEX EPOCHS
set -e
NAME=$1; RX=$2; EP=$3
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 122000 ]; do sleep 60; done
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind canto3b --init /opt/epode_runs/antirep_canto/final.pt --orig-hf /opt/epode_runs/init/canto_base_hf \
    --pairs $D/pairs_ifrl1_canto_mix.jsonl --out $R --objective apo_zero --beta 0.1 --lr 5e-6 --epochs $EP --train-only "$RX"
$PYO $E/run_eval.py --name $NAME --engine epode --kind canto3b --model $R/hf --batch 96 --tasks ifeval,chat_open,mtc,gsm8k,math500,humanevalplus,mbppplus,multiif
