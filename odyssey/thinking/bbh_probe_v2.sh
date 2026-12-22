#!/bin/bash
# bbh_probe.sh (RTX PRO 6000, 2026-12-18): why is BBH salient_translation_error_detection (6 options) BELOW chance (12% vs 16.7%)?
# v2 (12-18 12:05 UTC): also runs rbbh_cot (the peer-table BBH: lm-eval bbh_cot_fewshot, 3-shot, max_gen_toks 256) in the same server
# session, so the peer ranking is like-for-like. Re-runs three odd BBH subtasks (salient_translation, dyck_languages, word_sorting; 3-shot CoT, 750 items) on ramp_steep_34250 through the
# fast vLLM path with FE_FULL=1 (keeps prompts' targets, raw outputs and extracted answers). Runs in the GPU gap right after the night
# chain stops the teacher (the chain's later GPU steps all wait for a free GPU first). Out: /opt/h200_run/evals/bbh_probe_34250/
set -u; O=/opt/h200_run/evals/bbh_probe_34250; mkdir -p $O; L=$O/probe.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
PY=/opt/omni-tide-20261102/.venv/bin/python; F=/opt/h200_run/merges/ramp_steep_34250.pt
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton HF_DATASETS_CACHE=/opt/hf_eval/datasets
say "waiting for the teacher window to end"
until grep -q "B: GPU_BUSY cleared" /opt/teacher/night.log; do sleep 30; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 5000 ]; do sleep 10; done
say "GPU free, serving $F"
if EV_SEQS=512 /opt/epode_vllm/serve.sh start $F >> $L 2>&1; then
  FE_ITEMS=1 FE_FULL=1 timeout 1800 $PY /opt/h200_run/flag_eval_vllm.py $F /opt/flag_eval/full_C.json $O/bbh3.json \
    bbh_cot_fewshot_salient_translation_error_detection,bbh_cot_fewshot_dyck_languages,bbh_cot_fewshot_word_sorting 3 > $O/bbh3.log 2>&1 < /dev/null
  say "eval rc=$?: $(grep FLAGEVAL $O/bbh3.log | tr '\n' ';' | cut -c1-500)"
  FE_ITEMS=1 FE_FULL=1 FE_INCLUDE=/opt/h200_run/lm_tasks_rbbh timeout 2400 $PY /opt/h200_run/flag_eval_vllm.py $F /opt/flag_eval/full_C.json $O/rbbh_cot.json rbbh_cot 3 > $O/rbbh_cot.log 2>&1 < /dev/null
  say "rbbh_cot rc=$?: $(grep 'FLAGEVAL rbbh_cot ' $O/rbbh_cot.log | cut -c1-200)"
fi
/opt/epode_vllm/serve.sh stop >> $L 2>&1; say "done, server stopped"
