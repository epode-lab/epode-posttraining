# IF-recovery round: the two anti-repetition rounds cut Note's IFEval 28.7 -> 24.6 (short chosen replies taught it to under-write).
# On-policy self-failure pairs (IF-verified constraints, stop, copy, knowledge) from the anti-repetition model, mixed 1:1 with
# its anti-repetition pairs so the repetition gains are kept. usage: job_ifrec.sh MODEL KIND INIT_RUN ANTIREP_PAIRS
set -e
M=$1; K=$2; INIT=$3; AP=$4
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
W=/opt/epode_posttrain_upgrade_20261126/weights; POL=/opt/epode_runs/$INIT/hf
RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py
NAME=ifrec_$M
[ -s $D/pairs_$NAME.prompts.jsonl ] || (cd $C && PAIR_SEED=999 $PYO pairgen.py build $NAME 16000)
[ -f $D/pairs_$NAME.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind $K --model $POL --runtime $RT --batch 256 \
    --requests $D/pairs_$NAME.gen_in.jsonl --outs $D/pairs_$NAME.gen_out.jsonl && touch $D/pairs_$NAME.gen_out.jsonl.done; }
(cd $C && $PYO pairgen.py assemble $NAME)
python3 - $D/pairs_$NAME.jsonl $AP $D/pairs_${NAME}_mix.jsonl <<'PY'
import json, random, sys
a, ap, out = sys.argv[1:]
A = [json.loads(l) for l in open(a)]
B = [json.loads(l) for l in open(ap)]; random.Random(3).shuffle(B); B = B[: len(A)]
rows = A + B; random.Random(4).shuffle(rows)
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
from collections import Counter
print("IFREC_MIX", len(A), "self-failure", dict(Counter(r["kind"] for r in A)), "+", len(B), "anti-repetition")
PY
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind $K --init $POL/model.safetensors --orig-hf $W/$M --pairs $D/pairs_${NAME}_mix.jsonl --out $R \
    --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
$PYO $E/run_eval.py --name $NAME --engine epode --kind $K --model $R/hf
$PYO $E/p0suite.py gen $NAME epode $R/hf $K
echo IFREC_DONE
