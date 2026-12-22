# Saga round 1 of preference optimisation on INIT (S1): ALL on-policy failure pairs (pairgen) + ALL anti-repetition pairs
# (antirep.py) in one APO-zero run (the Canto recipe's pref round and anti-repetition round merged).
# usage: [AR_TAG=x] job_saga_pref1.sh INIT_RUN NAME [MICRO_PAIRS]   (AR_TAG picks pairs_antirep<TAG>_saga.jsonl)
set -e
INIT=$1; NAME=$2; MP=${3:-2}
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
python3 - $D/pairs_saga_$INIT.jsonl $D/pairs_antirep${AR_TAG}_saga.jsonl $D/pairs_${NAME}_mix.jsonl <<'PY'
import json, random, sys
a, b, out = sys.argv[1:]
A = [json.loads(l) for l in open(a)]; B = [json.loads(l) for l in open(b)]
rows = A + B; random.Random(11).shuffle(rows)
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print("PREF1_MIX", len(A), "failure +", len(B), "anti-repetition")
PY
INITW=$(python3 -c "import json; print(json.load(open('/opt/epode_runs/$INIT/LATEST.json'))['path'])")
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind saga7b --init $INITW --orig-hf /opt/epode_runs/init/saga_base_hf \
    --pairs $D/pairs_${NAME}_mix.jsonl --out $R --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2 --micro-pairs $MP
$PYO $E/run_eval.py --name $NAME --engine epode --kind saga7b --model $R/hf
LL_MEM_GB=80 $PYO $E/loglik.py --name $NAME --kind saga7b --model $R/hf
bash /opt/epode_data2/job_saga_fastmc.sh $NAME $R/final.pt
echo PREF1_DONE
