# Quality pairs alone made Note longer and broke stopping (qp_note: stop 93.7 -> 75.7, repetition 8.3 -> 22.7).
# Mixed round: quality pairs whose chosen reply is short (<= 1800 chars) + the self-failure behaviour pairs (stop / repetition /
# constraints), one APO-zero pass from the same init. usage: job_qpmix.sh S KIND INIT_HF BEHAVIOUR_PAIRS
set -e
S=$1; K=$2; POL=$3; BP=$4; CMAX=${CMAX:-700}
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; W=/opt/epode_posttrain_upgrade_20261126/weights
OUT=/opt/epode_data2/pairs_qpmix_$S.jsonl
python3 - $S $BP $OUT $CMAX <<"PY"
import json, random, sys
import glob, re
s, bp, out, cmax = sys.argv[1:]; cmax = int(cmax)
q = [json.loads(l) for l in open(f"/opt/epode_data2/pairs_qp_{s}.jsonl")]
q = [p for p in q if len(p["chosen"]) <= cmax]          # small models answer as briefly as possible
# brevity pairs: both teachers judged >= 8; the clearly shorter one is chosen, the >= 2x longer one rejected
Q = "/opt/epode_data2/qp"; sc = {}
for f in glob.glob(f"{Q}/qp.judge*.out.jsonl"):
    for l in open(f):
        o = json.loads(l); m = re.search(r'"score"\s*:\s*(\d+)', o["outputs"][0])
        if m: sc[o["id"]] = int(m.group(1))
req = {json.loads(l)["id"]: json.loads(l) for l in open(f"{Q}/qp.req.jsonl")}
T = {n: {json.loads(l)["id"]: json.loads(l) for l in open(f"{Q}/qp.{n}.out.jsonl")} for n in ("q17", "q4")}
bv = []
for rid in req:
    c = [(len(T[n][rid]["outputs"][0]), T[n][rid]["outputs"][0]) for n in ("q17", "q4")
         if rid in T[n] and T[n][rid]["finish"][0] == "stop" and sc.get(f"{n}|{rid}", 0) >= 8]
    if len(c) == 2:
        c.sort()
        if c[0][0] <= cmax and c[1][0] >= 2 * c[0][0]:
            bv.append(dict(id=rid, kind="brevity", messages=req[rid]["messages"], chosen=c[0][1], rejected=c[1][1]))
b = [json.loads(l) for l in open(bp)]
random.Random(7).shuffle(b); b = b[: max(len(q), 4000)]
rows = q + b + bv; random.Random(8).shuffle(rows)
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print("QPMIX", s, "quality", len(q), "behaviour", len(b), "brevity", len(bv), "cmax", cmax)
PY
R=/opt/epode_runs/qpmix_$S
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind $K --init $POL/model.safetensors --orig-hf $W/$S --pairs $OUT --out $R --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
$PYO $E/run_eval.py --name qpmix_$S --engine epode --kind $K --model $R/hf --tasks chat_open,mtc,ifeval,multiif,gsm8k,humanevalplus,mbppplus
$PYO $E/p0suite.py gen qpmix_$S epode $R/hf $K
echo QPMIX_DONE
