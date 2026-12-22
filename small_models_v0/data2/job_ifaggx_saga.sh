# Final aggregated IF run for Saga 7B (copy of job_ifaggx2.sh with the saga7b paths; MTC- and maths-guarded).
# usage: job_ifaggx.sh MODEL KIND INIT_RUN NAME EPOCHS "ROUND_NAMES" ANTIREP_PAIRS [REPLAY_PAIRS]
# - verifier pairs of the given IF-RL rounds, minus pairs whose request has language:response_language (Verse round 1 lost
#   MTC keep-language 25 -> 0), with chosen-longer pairs downsampled to at most half (it drifted to 60% and answers grew
#   44 -> 62 tokens, hurting MTC keep-length / number-only)
# - plus 1,000 anti-repetition pairs and the maths/code replay pairs (if given)
set -e
M=$1; K=$2; INIT=$3; NAME=$4; EP=$5; ROUNDS=$6; AP=$7; RP=${8:-}
PYO=/opt/omni-tide-20261102/.venv/bin/python; C=/opt/epode_data2/code/data2; E=/opt/epode_ev2/code/ev2; D=/opt/epode_data2
W=/opt/epode_posttrain_upgrade_20261126/weights; POL=/opt/epode_runs/$INIT/hf
case $K in canto3b) ORIG=/opt/epode_runs/init/canto_base_hf; EB=96;; saga7b) ORIG=/opt/epode_runs/init/saga_base_hf; EB=128;; *) ORIG=$W/$M; EB=128;; esac
INITW=$POL/model.safetensors; [ $K = canto3b -o $K = saga7b ] && INITW=$( [ -f /opt/epode_runs/$INIT/final.pt ] && echo /opt/epode_runs/$INIT/final.pt || python3 -c "import json; print(json.load(open('/opt/epode_runs/$INIT/LATEST.json'))['path'])")
python3 - "$ROUNDS" $AP "$RP" $D/pairs_$NAME.jsonl <<'PY'
import json, random, sys
rounds, ap, rp, out = sys.argv[1].split(), sys.argv[2], sys.argv[3], sys.argv[4]
D = "/opt/epode_data2"; rng = random.Random(21)
keep, drop_lang = [], 0
for r in rounds:
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/pairs_{r}.prompts.jsonl")}
    for l in open(f"{D}/pairs_{r}.jsonl"):
        x = json.loads(l); pid = x["id"][:-2] if x["id"].endswith("_t") else x["id"]
        ids = {c["id"] for c in P[pid]["checks"][-1]}
        if "language:response_language" in ids:
            drop_lang += 1; continue
        keep.append(x)
L = [x for x in keep if len(x["chosen"]) > len(x["rejected"])]; S = [x for x in keep if len(x["chosen"]) <= len(x["rejected"])]
rng.shuffle(L); L = L[: len(S)]
rows = L + S
B = [json.loads(l) for l in open(ap)]; rng.shuffle(B); rows += B[:int(__import__("os").environ.get("AP_N", "1000"))]
nrep = 0
if rp:
    R = [json.loads(l) for l in open(rp)]; rows += R; nrep = len(R)
rng.shuffle(rows)
open(out, "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
print("IFAGGX_MIX", len(rows), json.dumps(dict(if_pairs=len(L) + len(S), dropped_language=drop_lang, chosen_longer=len(L), replay=nrep)))
PY
R=/opt/epode_runs/$NAME
[ -f $R/hf/model.safetensors ] || $PYO $C/dpo_train.py --kind $K --init $INITW --orig-hf $ORIG --pairs $D/pairs_$NAME.jsonl --out $R \
    --objective apo_zero --beta 0.1 --lr 5e-6 --epochs $EP
$PYO $E/run_eval.py --name ${NAME}_ife --engine epode --kind $K --model $R/hf --batch $EB --tasks ifeval
$PYO $E/ifheld.py $INIT ${NAME}_ife
$PYO $E/run_eval.py --name $NAME --engine epode --kind $K --model $R/hf --batch $EB --tasks chat_open,mtc,ifeval,gsm8k,math500,humanevalplus,mbppplus,multiif
LL_MEM_GB=80 $PYO $E/loglik.py --name $NAME --kind $K --model $R/hf
[ $K = saga7b ] && bash /opt/epode_data2/job_saga_fastmc.sh $NAME $R/final.pt
echo IFAGGX_DONE
