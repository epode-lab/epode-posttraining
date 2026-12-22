# Saga: on-policy sampling only (no training) for the first preference round, so it can run while an SFT stage holds
# the GPU memory a 7B preference run needs. usage: job_saga_pairs.sh INIT_RUN
#  (1) failure pairs (pairgen: IF / behaviour / knowledge / chat prompts; greedy answers of INIT, as job_pref.sh)
#  (2) anti-repetition pairs (antirep.py: long-form requests, 1,536-token budget, as job_antirep.sh)
set -e
INIT=$1
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
POL=/opt/epode_runs/$INIT/hf; NAME=saga_$INIT
[ -f $D/pairs_$NAME.prompts.jsonl ] || (cd $C && $PYO pairgen.py build $NAME 30000)
[ -f $D/pairs_$NAME.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind saga7b --model $POL --requests $D/pairs_$NAME.gen_in.jsonl --outs $D/pairs_$NAME.gen_out.jsonl && touch $D/pairs_$NAME.gen_out.jsonl.done; }
(cd $C && $PYO pairgen.py assemble $NAME)
AN=antirep${AR_TAG}_saga
[ -s $D/pairs_$AN.prompts.jsonl ] || $PYO $C/antirep.py build $AN saga 10000 2000
[ -f $D/pairs_$AN.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind saga7b --model $POL --requests $D/pairs_$AN.gen_in.jsonl --outs $D/pairs_$AN.gen_out.jsonl && touch $D/pairs_$AN.gen_out.jsonl.done; }
echo SAGA_PAIRS_DONE
