#!/bin/bash
# MT-Bench noise check, part 2 (2026-11-28 08:05: the other chat candidates; part 1 showed DPO v3m at 3.31 / 2.77 / 2.96 over three seeds). Two near-identical soups scored 3.20 and 2.79 on the chat-suite absolute score, so a
# single generation pass (T 0.7) is too noisy to rank models that differ by ~0.3. Each model is re-generated with two more seeds
# (chat_eval_s.py = chat_eval.py with the sampling seed from CHAT_SEED) and scored by the same judge; the mean over 3 seeds decides.
L=/opt/saga_loop; S=/opt/saga_chat; RC=/opt/keyframe-v12-20261106/runs17/chat; LG=$L/logs/mtnoise.log
J=/opt/saga_loop/dl/qwen38_27b_fp8; VP=/opt/vllm-venv/bin/python; JQ=/opt/vllm-q38b-venv/bin/python
say() { echo "$(date -u +%T) MTN $*" >> $LG; }
until grep -q MTNOISE_DONE $L/logs/mtnoise.log 2>/dev/null; do sleep 30; done
cd $RC
[ -s chat_eval_s.py ] || sed "s/seed=1234, stop_token_ids/seed=int(os.environ.get('CHAT_SEED', '1234')), stop_token_ids/; s/max_tokens=1024, seed=1234)/max_tokens=1024, seed=int(os.environ.get('CHAT_SEED', '1234')))/" chat_eval.py > chat_eval_s.py
grep -c CHAT_SEED chat_eval_s.py >> $LG
for m in chat1_x24q:$S/hfx/chat1_x24q chat3_x24q:$S/hfx/chat3_x24q g_dpo3m6_chat3_4:/dev/shm/hfx/g_dpo3m6_chat3_4 g_dpo3m_chat2_0.5:/dev/shm/hfx/g_dpo3m_chat2_0.5; do
  n=${m%%:*}; p=${m#*:}
  for s in 2 3; do
    CHAT_SEED=$s PYTHONPATH=$S/vplug $VP chat_eval_s.py gen ${n}__s$s $p --epode saga7b --util 0.5 2>&1 | grep CHAT_GEN >> $LG
    $JQ chat_eval.py score ${n}__s$s --judge $J --util 0.6 2>&1 | grep CHAT_SCORE >> $LG
  done
done
say MTNOISE2_DONE
