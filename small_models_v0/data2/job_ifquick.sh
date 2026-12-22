# Quick IFEval for an IF-RL round: waits until the round's model is exported, then scores IFEval only (separate result name
# NAME_ife, so the round's own full evaluation is untouched) and the held-out-type split. usage: job_ifquick.sh NAME INIT_RUN
set -e
NAME=$1; INIT=$2
PYO=/opt/omni-tide-20261102/.venv/bin/python; E=/opt/epode_ev2/code/ev2
while [ ! -f /opt/epode_runs/$NAME/hf/model.safetensors ]; do sleep 30; done
sleep 20
$PYO $E/run_eval.py --name ${NAME}_ife --engine epode --kind note05b --model /opt/epode_runs/$NAME/hf --tasks ifeval
$PYO $E/ifheld.py $INIT ${NAME}_ife
