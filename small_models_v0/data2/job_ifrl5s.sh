# IFEval-first track for Note, one round of on-policy preference optimisation with a verifier reward (ifrl.py).
# Round 5+: adaptive curriculum (IFRL_ADAPT), teacher rescue of all-fail prompts, IFRL_MAXNEW.
# Generalised for Canto (runtime, original HF dir, native init checkpoint, batch sizes).
# Sharded, resumable sampling (NSH processes).
# usage: job_ifrl5s.sh MODEL KIND INIT_RUN ROUND N K SEED ANTIREP_PAIRS
# The policy samples K answers (T 0.8, top-p 0.95) per new constraint request; pairs = passing vs failing samples of the same
# prompt. ~1,000 of R2's anti-repetition pairs are mixed in only to hold the stop / repetition floor.
set -e
M=$1; K=$2; INIT=$3; RND=$4; NP=$5; KS=$6; SEED=$7; AP=$8
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
W=/opt/epode_posttrain_upgrade_20261126/weights; POL=/opt/epode_runs/$INIT/hf
case $K in canto3b) RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/canto_v1/modeling_epode.py; ORIG=/opt/epode_runs/init/canto_base_hf; GB=128; EB=96;;
           saga7b) RT=none; ORIG=/opt/epode_runs/init/saga_base_hf; GB=128; EB=128;;
           *) RT=/opt/epode_posttrain_upgrade_20261126/eval_runtime/note_verse/modeling_epode.py; ORIG=$W/$M; GB=384; EB=128;; esac
INITW=$POL/model.safetensors; [ $K = canto3b -o $K = saga7b ] && INITW=$( [ -f /opt/epode_runs/$INIT/final.pt ] && echo /opt/epode_runs/$INIT/final.pt || python3 -c "import json; print(json.load(open('/opt/epode_runs/$INIT/LATEST.json'))['path'])")
NAME=ifrl${RND}_$M
[ -s $D/pairs_$NAME.prompts.jsonl ] || (cd $C && $PYO ifrl.py build $NAME $NP $KS $SEED)
# sampling: one process: 4 parallel shards were no faster (GPU-bound)
# sampling: resumes what earlier attempts wrote (shard_*.out), splits the rest into $NSH parallel processes
# (generation is CPU-bound per process on this pod; one process left the GPU mostly idle)
NSH=${NSH:-4}
if [ ! -f $D/pairs_$NAME.gen_out.jsonl.done ]; then
  python3 - $D/pairs_$NAME.gen_in.jsonl $D/pairs_$NAME $NSH <<'PY'
import glob, json, sys
gin, pre, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
done = set()
for f in glob.glob(pre + ".shard_*.out"):
    for l in open(f):
        try: done.add(json.loads(l)["id"])
        except Exception: pass
rest = [l for l in open(gin) if json.loads(l)["id"] not in done]
for i in range(n):
    open(f"{pre}.part{i}", "w").writelines(rest[i::n])
print("RESUME", len(done), "done,", len(rest), "left in", n, "parts")
PY
  for i in $(seq 0 $((NSH-1))); do
    GEN_TEMP=0.8 GEN_TOP_P=0.95 $PYO $E/gen.py --engine epode --kind $K --model $POL --runtime $RT --batch $GB \
      --requests $D/pairs_$NAME.part$i --outs $D/pairs_$NAME.shard_p$i.out & done
  wait
  python3 - $D/pairs_$NAME.gen_in.jsonl $D/pairs_$NAME $D/pairs_$NAME.gen_out.jsonl <<'PY'
import glob, json, sys
gin, pre, out = sys.argv[1:]
seen, rows = set(), []
for f in sorted(glob.glob(pre + ".shard_*.out")):
    for l in open(f):
        try: o = json.loads(l)
        except Exception: continue
        if o["id"] not in seen: seen.add(o["id"]); rows.append(l if l.endswith("\n") else l + "\n")
need = sum(1 for _ in open(gin))
assert len(seen) == need, (len(seen), need)
open(out, "w").writelines(rows)
print("MERGED", len(rows))
PY
  touch $D/pairs_$NAME.gen_out.jsonl.done
fi
# teacher rescue: prompts where all K student samples failed get one greedy answer from the local Qwen3-30B-A3B-Instruct
if [ ! -f $D/pairs_$NAME.teacher_out.jsonl.done ]; then
  (cd $C && $PYO ifrl.py rescue $NAME)
  GEN_STREAM=1 VLLM_MAX_SEQS=512 VLLM_KV_GB=40 /opt/vllm-venv/bin/python $E/gen.py --engine vllm --model /opt/saga_chat/models/qwen3_30b_fp8 \
    --gpu-util 0.30 --requests $D/pairs_$NAME.teacher_in.jsonl --outs $D/pairs_$NAME.teacher_out.jsonl && touch $D/pairs_$NAME.teacher_out.jsonl.done
fi
(cd $C && $PYO ifrl.py assemble $NAME)
python3 - $D/pairs_$NAME.jsonl $AP $D/pairs_${NAME}_mix.jsonl <<'PY'
import json, random, sys
a, ap, out = sys.argv[1:]
A = [json.loads(l) for l in open(a)]
B = [json.loads(l) for l in open(ap)]; random.Random(9).shuffle(B); B = B[:1000]
rows = A + B; random.Random(10).shuffle(rows)
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print("IFRL_MIX", len(A), "verifier pairs +", len(B), "anti-repetition")
PY
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind $K --init $INITW --orig-hf $ORIG --pairs $D/pairs_${NAME}_mix.jsonl --out $R \
    --objective apo_zero --beta 0.1 --lr 5e-6 --epochs 2
# IFEval first (minutes after training), then the rest; Multi-IF (the slowest task) runs in parallel under NAME_mif
$PYO $E/run_eval.py --name ${NAME}_ife --engine epode --kind $K --model $R/hf --batch $EB --tasks ifeval
$PYO $E/ifheld.py $INIT ${NAME}_ife
$PYO $E/run_eval.py --name ${NAME}_mif --engine epode --kind $K --model $R/hf --batch $EB --tasks multiif &
$PYO $E/run_eval.py --name $NAME --engine epode --kind $K --model $R/hf --batch $EB --tasks chat_open,mtc,ifeval,gsm8k,math500,humanevalplus,mbppplus
wait
echo IFRL_DONE
