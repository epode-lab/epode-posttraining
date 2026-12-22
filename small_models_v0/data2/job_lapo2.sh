# Round 3 v2 for Note. lapo_note (v1) over-corrected: replies 2x longer, soft repetition 17.7, natural stop 95.0, MTC 30.8
# (it had no behaviour pairs and 71% of its pairs had the longer reply as chosen). v2 keeps 2,500 of the v1 length-aware pairs
# (bucket shares kept) and adds back 2,000 behaviour pairs (as in R1) and 1,000 of R2's anti-repetition pairs, so the
# chosen-longer share is near one half. Same init (R2), objective and hyper-parameters as v1.
# usage: job_lapo2.sh MODEL KIND INIT_RUN BEHAVIOUR_PAIRS ANTIREP_PAIRS
set -e
M=$1; K=$2; INIT=$3; BP=$4; AP=$5
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
W=/opt/epode_posttrain_upgrade_20261126/weights; POL=/opt/epode_runs/$INIT/hf
# LAPO_EXCL: comma-separated buckets left out (v3: "multi" - its cumulative-constraint pairs taught the model to keep earlier
# constraints, which broke MTC cancel / correction turns 21-25% -> 4%). NAME tag via LAPO_TAG.
NAME=lapo${LAPO_TAG:-2}_$M
LAPO_EXCL=${LAPO_EXCL:-} python3 - $D/pairs_lapo_$M.jsonl $BP $AP $D/pairs_$NAME.jsonl <<'PY'
import json, os, random, sys
from collections import Counter, defaultdict
lp, bp, ap, out = sys.argv[1:]
rng = random.Random(11)
L = [json.loads(l) for l in open(lp)]
by = defaultdict(list)
excl = {x for x in os.environ.get("LAPO_EXCL", "").split(",") if x}
for r in L:
    if r["kind"].split(":")[0] not in excl:
        by[r["kind"].split(":")[0]].append(r)
keep = []
for b, v in by.items():
    rng.shuffle(v); keep += v[: round(len(v) * 2500 / len(L))]
B = [json.loads(l) for l in open(bp)]; rng.shuffle(B); B = B[:2000]
A = [json.loads(l) for l in open(ap)]; rng.shuffle(A); A = A[:1000]
rows = keep + B + A; rng.shuffle(rows)
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
longer = sum(len(r["chosen"]) > len(r["rejected"]) for r in rows) / len(rows)
print("LAPO2_MIX", len(keep), "length-aware +", len(B), "behaviour +", len(A), "anti-repetition; chosen longer share", round(longer, 2),
      json.dumps(Counter(r["kind"].split(":")[0] for r in keep)))
PY
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind $K --init $POL/model.safetensors --orig-hf $W/$M --pairs $D/pairs_$NAME.jsonl --out $R \
    --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
$PYO $E/run_eval.py --name $NAME --engine epode --kind $K --model $R/hf
echo LAPO2_DONE
