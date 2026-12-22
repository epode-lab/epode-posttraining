# Canto 3.3B Reasoning: SFT from the Canto chat S2 checkpoint on verified long-reasoning math/code + chat replay,
# then eval under the reasoning protocol (token budget floor 3584, scored after </think>).
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
S2=/opt/epode_runs/${INIT_RUN:-s2_canto_lr1.5e-5}
LR=${LR:-1e-5}; EPOCHS=${EPOCHS:-2}; CHAT=${CHAT_SHARE:-0.25}
until [ -f $S2/hf/model.safetensors ]; do sleep 30; done
until [ $(wc -l < $D/rgen_think.out.jsonl) -ge ${THINK_MIN:-16000} ]; do sleep 60; done  # enough verified-candidate outputs
cd $C && $PYO rgen.py assemble think
MX=$D/mix/reason_canto; rm -rf $MX
$PYO $C/select_reason.py $CHAT $MX/src | tee $MX.sel.json
$PYO $C/mixpack.py --kind canto3b --train $MX/src/train.jsonl --val $MX/src/val.jsonl --out $MX/pack --name reason_canto
TOK=$(python3 -c "import json; d=json.load(open('$MX.sel.json')); print(int((d['think_tok']+d['chat_tok'])*$EPOCHS))")
INIT=$(python3 -c "import json; print(json.load(open('$S2/LATEST.json'))['path'])")
R=/opt/epode_runs/reason_canto_lr$LR
$PYO $C/run_sft.py --kind canto3b --init $INIT --orig-hf /opt/epode_runs/init/canto_base_hf --data $MX/pack/pack --out $R \
  --run-id reason_canto_lr$LR --loss-tokens $TOK --lr $LR --emb-lr $LR --rows-per-step 48 --micro 4
$PYO $E/run_eval.py --name reason_canto_lr$LR --engine epode --kind canto3b --model $R/hf --batch 96 --min-new 3584 \
  --tasks gsm8k,math500,humanevalplus,mbppplus,chat_open,ifeval
