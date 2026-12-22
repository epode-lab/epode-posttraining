# usage: job_pref.sh MODEL KIND INIT_RUN N_PROMPTS ORIG_HF   (on-policy APO after Stage 3)
set -e
M=$1; K=$2; INIT=$3; N=$4; ORIG=$5
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
POL=/opt/epode_runs/$INIT/hf; NAME=${M}_$INIT
RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py; [ $K = canto3b ] && RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py
until [ -f $POL/model.safetensors ] && [ -f $D/ifgen_verified.jsonl ]; do sleep 30; done
[ -f $D/pairs_$NAME.prompts.jsonl ] || (cd $C && $PYO pairgen.py build $NAME $N)
[ -f $D/pairs_$NAME.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind $K --model $POL --runtime $RT --batch 256 --requests $D/pairs_$NAME.gen_in.jsonl --outs $D/pairs_$NAME.gen_out.jsonl && touch $D/pairs_$NAME.gen_out.jsonl.done; }
cd $C && $PYO pairgen.py assemble $NAME
INITW=$POL/model.safetensors; [ $K = canto3b -o $K = saga7b ] && INITW=$( [ -f /opt/epode_runs/$INIT/LATEST.json ] && python3 -c "import json; print(json.load(open(\"/opt/epode_runs/$INIT/LATEST.json\"))[\"path\"])" || echo /opt/epode_runs/$INIT/final.pt)
R=/opt/epode_runs/apo_$NAME
$PYO $C/dpo_train.py --kind $K --init $INITW --orig-hf $ORIG --pairs $D/pairs_$NAME.jsonl --out $R --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
$PYO $E/run_eval.py --name apo_$NAME --engine epode --kind $K --model $R/hf
$PYO $E/loglik.py --name apo_$NAME --kind $K --model $R/hf
