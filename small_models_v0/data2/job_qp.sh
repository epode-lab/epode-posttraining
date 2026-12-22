# Judge-selected quality preference round for Note and Verse (P0: WildBench / AlpacaEval / Arena-Hard / MT-Bench quality).
set -e
PYO=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2
Q=/opt/epode_data2/qp; W=/opt/epode_posttrain_upgrade_20261126/weights; RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py
declare -A POL=([note]=/opt/epode_runs/s4_note_lr2e-5/hf [verse]=/opt/epode_runs/apo_verse_apo_verse_s3_verse_lr1.5e-5/hf)
declare -A KIND=([note]=note05b [verse]=verse1b)
[ -s $Q/qp.req.jsonl ] || $PYO $C/qpref.py build ${QP_N:-6000}
pids=()
for t in q17:Qwen3-1.7B q4:Qwen3-4B; do n=${t%%:*}; m=${t##*:}
  [ -f $Q/qp.$n.out.jsonl.done ] || ( GEN_STREAM=1 VLLM_KV_GB=18 VLLM_MAX_SEQS=512 $VP $E/gen.py --engine vllm --model /opt/epode_ref_models/$m \
      --chat-kwargs '{"enable_thinking": false}' --gpu-util 0.14 --requests $Q/qp.req.jsonl --outs $Q/qp.$n.out.jsonl && touch $Q/qp.$n.out.jsonl.done ) &
  pids+=($!); sleep 90
done
for s in note verse; do
  [ -f $Q/qp.$s.out.jsonl.done ] || ( $PYO $E/gen.py --engine epode --kind ${KIND[$s]} --model ${POL[$s]} --runtime $RT --batch 256 \
      --requests $Q/qp.req.jsonl --outs $Q/qp.$s.out.jsonl && touch $Q/qp.$s.out.jsonl.done ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
for n in q17 q4 note verse; do [ -f $Q/qp.$n.out.jsonl.done ] || { echo "gen $n failed"; exit 1; }; done
if [ ! -s $Q/qp.judge.out.jsonl ]; then
  $PYO $C/qpref.py judge q17 q4 note verse
  GEN_STREAM=1 VLLM_MAX_SEQS=512 VLLM_KV_GB=${JUDGE_KV_GB:-40} $VP $E/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 \
      --gpu-util ${JUDGE_UTIL:-0.30} --requests $Q/qp.judge.req.jsonl --outs $Q/qp.judge.out.jsonl.part && mv $Q/qp.judge.out.jsonl.part $Q/qp.judge.out.jsonl
fi
for s in note verse; do $PYO $C/qpref.py assemble $s; done
for s in note verse; do
  R=/opt/epode_runs/qp_$s
  [ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind ${KIND[$s]} --init ${POL[$s]}/model.safetensors --orig-hf $W/$s \
      --pairs /opt/epode_data2/pairs_qp_$s.jsonl --out $R --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
  $PYO $E/run_eval.py --name qp_$s --engine epode --kind ${KIND[$s]} --model $R/hf --tasks chat_open,mtc,ifeval,multiif,gsm8k,humanevalplus,mbppplus
  $PYO $E/p0suite.py gen qp_$s epode $R/hf ${KIND[$s]}
done
echo QP_DONE
