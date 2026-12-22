set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
POL=/opt/epode_runs/s2_note_lr3e-5/hf; W=/opt/epode_posttrain_upgrade_20261126/weights/note
until [ -f $POL/model.safetensors ]; do sleep 30; done
[ -f $D/pairs_note_s2pilot.gen_out.jsonl.done ] || { $PYO $E/gen.py --engine epode --kind note05b --model $POL --runtime /opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py --requests $D/pairs_note_s2pilot.gen_in.jsonl --outs $D/pairs_note_s2pilot.gen_out.jsonl && touch $D/pairs_note_s2pilot.gen_out.jsonl.done; }
cd $C && $PYO pairgen.py assemble note_s2pilot
for V in "dpo --beta 0.1" "dpo --beta 0.1 --lnorm" "apo_zero --beta 0.1"; do
  N=$(echo $V | tr -d " -" | cut -c1-20); R=/opt/epode_runs/dpo_note_s2pilot_$N
  $PYO $C/dpo_train.py --kind note05b --init $POL/model.safetensors --orig-hf $W --pairs $D/pairs_note_s2pilot.jsonl --out $R --objective $V --lr 2e-6 --epochs 1
  $PYO $E/run_eval.py --name dpo_note_s2pilot_$N --engine epode --kind note05b --model $R/hf --tasks chat_open,mtc,ifeval
done
