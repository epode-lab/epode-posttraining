#!/bin/bash
# chat-mode GSM8K for the Saga chat line (diagnostic), after the DPO round-2 and soup evaluations
L=/opt/saga_loop; S=/opt/saga_chat
until grep -q DPO4_DONE $L/logs/dpo4.log 2>/dev/null && grep -q MIX_EVAL_DONE $L/logs/soup_grid.log 2>/dev/null; do sleep 30; done
cd /opt/keyframe-v12-20261106/runs17/chat
for n in tf_x24q_F3 sft3_x24q dpo3m_x24q v3mp_x24q dpo4_x24q g_dpo3m_v3mp_0.5; do
  [ -d $S/hfx/$n ] || continue
  HF_HOME=/opt/hf17 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_MOE_FP16=0 PYTHONPATH=$S/vplug:/opt/keyframe-v12-20261106:/opt/keyframe-v12-20261106/runs17/chat \
    /opt/vllm-venv/bin/python $L/code/gsm_chat.py $n $S/hfx/$n 2>&1 | grep -E "GSM_CHAT|Error" | tail -2 >> $L/logs/gsm_chat.log
done
echo "$(date -u +%T) GSM_CHAT_DONE" >> $L/logs/gsm_chat.log
