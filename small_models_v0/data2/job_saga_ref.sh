# Saga 7B x24q base: reference evals on the ev2 harness (chat suite + log-likelihood), the gate for every later stage.
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; E=/opt/epode_ev2/code/ev2
M=/opt/epode_runs/init/saga_base_hf
$PYO $E/run_eval.py --name saga_base --engine epode --kind saga7b --model $M
LL_MEM_GB=80 $PYO $E/loglik.py --name saga_base --kind saga7b --model $M
