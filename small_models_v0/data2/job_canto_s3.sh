# Canto S3: math/code repair SFT from S2 (verified 30B-Instruct solutions + replay), eval, then APO on S3.
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
S2=/opt/epode_runs/s2_canto_lr1.5e-5
until [ -f $D/rgen_chat_verified.jsonl ] && [ $D/rgen_chat_verified.jsonl -nt $D/rgen_chat.out.jsonl ]; do sleep 30; done
MX=$D/mix/s3_canto
[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX && $PYO $C/select_canto_s3.py 40000000 $MX/src && $PYO $C/mixpack.py --kind canto3b --train $MX/src/train.jsonl --val $MX/src/val.jsonl --out $MX/pack --name s3_canto)
INIT=$(python3 -c "import json; print(json.load(open('$S2/LATEST.json'))['path'])")
R=/opt/epode_runs/s3_canto_lr1e-5
$PYO $C/run_sft.py --kind canto3b --init $INIT --orig-hf /opt/epode_runs/init/canto_base_hf --data $MX/pack/pack --out $R --run-id s3_canto_lr1e-5 --loss-tokens 40000000 --lr 1e-5 --emb-lr 1e-5 --rows-per-step 48 --micro 4
$PYO $E/run_eval.py --name s3_canto_lr1e-5 --engine epode --kind canto3b --model $R/hf --batch 128
