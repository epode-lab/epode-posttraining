# Maths / code guard for the IF track (Canto round 1 lost 2 points of MATH-500 and 3.7 of HumanEval+).
# On-policy replay pairs: the IF-trained policy answers training-pool maths and code requests (lapo.py replay sources);
# a wrong final answer / unparsable or missing code is rejected against the verified teacher solution.
# usage: job_replay.sh MODEL KIND POLICY_RUN NAME SCALE
set -e
M=$1; K=$2; POLR=$3; NAME=$4; SC=$5
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
case $K in canto3b) RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py; GB=128;;
           *) RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py; GB=256;; esac
if [ ! -s $D/pairs_$NAME.prompts.jsonl ]; then
  (cd $C && $PYO lapo.py build ${NAME}_all $M $SC)
  python3 - $D/pairs_${NAME}_all.prompts.jsonl $D/pairs_$NAME.prompts.jsonl $D/pairs_$NAME.gen_in.jsonl <<'PY'
import json, sys
src, p, g = sys.argv[1:]
rows = [json.loads(l) for l in open(src) if json.loads(l)["src"] in ("math", "code")]
open(p, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
open(g, "w").writelines(json.dumps(dict(id=r["id"], messages=r["messages"], max_new=1536), ensure_ascii=False) + "\n" for r in rows)
print("REPLAY_PROMPTS", len(rows))
PY
fi
[ -f $D/pairs_$NAME.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind $K --model /opt/epode_runs/$POLR/hf --runtime $RT --batch $GB \
    --requests $D/pairs_$NAME.gen_in.jsonl --outs $D/pairs_$NAME.gen_out.jsonl && touch $D/pairs_$NAME.gen_out.jsonl.done; }
(cd $C && $PYO lapo.py assemble $NAME 20000)
echo REPLAY_DONE
