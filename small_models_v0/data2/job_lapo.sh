# Round 3 for Note: length-aware preference optimisation (lapo.py). Init = the anti-repetition round-2 model; on-policy failures
# of that model in five buckets (long 30 / constraints 25 / repetition 20 / multi-turn 10 / math+code 15), chosen length follows
# the request (no 700-char cap). usage: job_lapo.sh MODEL KIND INIT_RUN TOTAL REP_FILL_PAIRS
set -e
M=$1; K=$2; INIT=$3; TOT=$4; FILL=$5
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
W=/opt/epode_posttrain_upgrade_20261126/weights; POL=/opt/epode_runs/$INIT/hf
RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py
NAME=lapo${LAPO_TAG}_$M
[ -s $D/pairs_$NAME.prompts.jsonl ] || (cd $C && $PYO lapo.py build $NAME $M)
[ -f $D/pairs_$NAME.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind $K --model $POL --runtime $RT --batch 256 \
    --requests $D/pairs_$NAME.gen_in.jsonl --outs $D/pairs_$NAME.gen_out.jsonl && touch $D/pairs_$NAME.gen_out.jsonl.done; }
(cd $C && LAPO_REP_FILL=$FILL $PYO lapo.py assemble $NAME $TOT)
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind $K --init $POL/model.safetensors --orig-hf $W/$M --pairs $D/pairs_$NAME.jsonl --out $R \
    --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
$PYO $E/run_eval.py --name $NAME --engine epode --kind $K --model $R/hf
$PYO $E/p0suite.py gen $NAME epode $R/hf $K
echo LAPO_DONE
