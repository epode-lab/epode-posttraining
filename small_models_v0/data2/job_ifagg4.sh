# Note IFEval plateau (rounds 4-6 at 34-35): one training run on the union of rounds 1-6 verifier pairs (~19k, incl.
# teacher-rescue pairs) + 1,000 anti-repetition pairs, from round 4. IFEval first, then the rest.
# waits for round 7 pairs (written by assemble, before round-7 training)
while [ ! -f /opt/epode_runs/ifrl7_note/events.jsonl ] && [ ! -f /opt/epode_runs/ifrl7_note/hf/model.safetensors ]; do sleep 60; done
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
W=/opt/epode_posttrain_upgrade_20261126/weights; INIT=ifrl4_note; POL=/opt/epode_runs/$INIT/hf; NAME=ifagg4_note
python3 - $D/pairs_ifrl1_note.jsonl $D/pairs_ifrl2_note.jsonl $D/pairs_ifrl3_note.jsonl $D/pairs_ifrl4_note.jsonl $D/pairs_ifrl5_note.jsonl $D/pairs_ifrl6_note.jsonl $D/pairs_ifrl7_note.jsonl $D/pairs_antirep2_note.jsonl $D/pairs_$NAME.jsonl <<'PY'
import json, random, sys
*ins, ap, out = sys.argv[1:]
rows = [json.loads(l) for f in ins for l in open(f)]
B = [json.loads(l) for l in open(ap)]; random.Random(9).shuffle(B)
rows += B[:1000]; random.Random(11).shuffle(rows)
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print("IFAGG_MIX", len(rows))
PY
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind note05b --init $POL/model.safetensors --orig-hf $W/note --pairs $D/pairs_$NAME.jsonl --out $R \
    --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 3
$PYO $E/run_eval.py --name ${NAME}_ife --engine epode --kind note05b --model $R/hf --tasks ifeval
$PYO $E/ifheld.py $INIT ${NAME}_ife
$PYO $E/run_eval.py --name $NAME --engine epode --kind note05b --model $R/hf --tasks chat_open,mtc,ifeval,multiif,gsm8k,math500,humanevalplus,mbppplus
echo IFAGG_DONE
