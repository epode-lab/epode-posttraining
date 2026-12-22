set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
MX=/opt/epode_data2/mix/s1_canto
[ -f $MX/pack/DATA_READY.json ] || (rm -rf $MX/pack && mkdir -p $MX && $PYO $C/mixpack.py --kind canto3b --train /opt/epode_data2/mix/s1_verse/src/train.jsonl --val /opt/epode_data2/mix/s1_verse/src/val.jsonl --out $MX/pack --name s1_canto)
R=/opt/epode_runs/s1_canto_ri_lr2e-5
$PYO $C/run_sft.py --kind canto3b --init /opt/epode_runs/init/canto_base_ri.pt --orig-hf /opt/epode_runs/init/canto_base_hf --data $MX/pack/pack --out $R --run-id s1_canto_ri_lr2e-5 --loss-tokens 60000000 --lr 2e-5 --emb-lr 2e-5 --rows-per-step 48 --micro 4
$PYO $E/run_eval.py --name s1_canto_ri_lr2e-5 --engine epode --kind canto3b --model $R/hf --batch 96
$PYO $E/loglik.py --name s1_canto_ri_lr2e-5 --kind canto3b --model $R/hf
