# Anti-repetition distillation round. usage: job_antirep.sh MODEL KIND INIT_RUN CAP N BEHAVIOUR_PAIRS
set -e
M=$1; K=$2; INIT=$3; CAP=$4; N=$5; BP=$6
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
W=/opt/epode_posttrain_upgrade_20261126/weights; POL=/opt/epode_runs/$INIT/hf
case $K in canto3b) RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py; ORIG=/opt/epode_runs/init/canto_base_hf; B=128;;
           saga7b) RT=none; ORIG=/opt/epode_runs/init/saga_base_hf; B=128;;
           *) RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py; ORIG=$W/$M; B=256;; esac
NAME=antirep${AR_TAG}_$M
[ -s $D/pairs_$NAME.prompts.jsonl ] || $PYO $C/antirep.py build $NAME $M $N $CAP
[ -f $D/pairs_$NAME.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind $K --model $POL --runtime $RT --batch $B \
    --requests $D/pairs_$NAME.gen_in.jsonl --outs $D/pairs_$NAME.gen_out.jsonl && touch $D/pairs_$NAME.gen_out.jsonl.done; }
$PYO $C/antirep.py assemble $NAME
python3 - $D/pairs_$NAME.jsonl $BP $D/pairs_${NAME}_mix.jsonl <<'PY'
import json, random, sys
a, bp, out = sys.argv[1:]
A = [json.loads(l) for l in open(a)]
B = [json.loads(l) for l in open(bp)]; random.Random(5).shuffle(B); B = B[: max(2000, len(A))]
rows = A + B; random.Random(6).shuffle(rows)
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print("ANTIREP_MIX", len(A), "antirep +", len(B), "behaviour")
PY
INITW=$POL/model.safetensors; [ $K = canto3b -o $K = saga7b ] && INITW=$( [ -f /opt/epode_runs/$INIT/final.pt ] && echo /opt/epode_runs/$INIT/final.pt || python3 -c "import json; print(json.load(open('/opt/epode_runs/$INIT/LATEST.json'))['path'])")
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind $K --init $INITW --orig-hf $ORIG --pairs $D/pairs_${NAME}_mix.jsonl --out $R \
    --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
$PYO $E/run_eval.py --name $NAME --engine epode --kind $K --model $R/hf --batch $([ $K = canto3b ] && echo 96 || echo 128)
$PYO $E/p0suite.py gen $NAME epode $R/hf $K --batch $([ $K = canto3b ] && echo 96 || echo 128)
echo ANTIREP_DONE
