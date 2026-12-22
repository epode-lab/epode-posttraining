set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
S1=/opt/epode_runs/s1_canto_ri_lr2e-5
until [ -f $D/distill3_teacher.jsonl ] && [ -f $D/judge_d3.scores.json ] && [ -f $S1/hf/model.safetensors ]; do sleep 30; done
MX=$D/mix/s2_canto
[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX/pack && $PYO $C/select_canto.py 200000000 $MX/src && $PYO $C/mixpack.py --kind canto3b --train $MX/src/train.jsonl --val $MX/src/val.jsonl --out $MX/pack --name s2_canto)
INIT=$(python3 -c "import json; print(json.load(open(\"$S1/LATEST.json\"))[\"path\"])")
R=/opt/epode_runs/s2_canto_lr1.5e-5
$PYO $C/run_sft.py --kind canto3b --init $INIT --orig-hf /opt/epode_runs/init/canto_base_hf --data $MX/pack/pack --out $R --run-id s2_canto_lr1.5e-5 --loss-tokens 125000000 --lr 1.5e-5 --emb-lr 1.5e-5 --rows-per-step 48 --micro 4
$PYO $E/run_eval.py --name s2_canto_lr1.5e-5 --engine epode --kind canto3b --model $R/hf --batch 96
$PYO $E/loglik.py --name s2_canto_lr1.5e-5 --kind canto3b --model $R/hf
