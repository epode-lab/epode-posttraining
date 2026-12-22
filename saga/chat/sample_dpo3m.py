"""On-policy samples for the maths / code DPO (2026-11-27; /opt/vllm-venv with the Epode vLLM plugin): N replies per prompt from
an exported Saga chat checkpoint, rendered with chat_format exactly as trained (same path as chat_eval.py gen), stop at END / EOT.
usage: sample_dpo3m.py EXPORT_DIR IN.jsonl OUT.jsonl [--n 6] [--util 0.85]"""
import argparse, json, os, sys
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
ap = argparse.ArgumentParser(); ap.add_argument('export'); ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=6); ap.add_argument('--util', type=float, default=0.85); ap.add_argument('--shard', default='0/1'); a = ap.parse_args()
import chat_format as CF
from vllm import LLM, SamplingParams
K = 'saga7b'; enc = CF.encoder(K); stop = [CF.END_ID[K], CF.EOT_ID[K]]
rows = [json.loads(l) for l in open(a.inp)]
_i, _n = map(int, a.shard.split('/')); rows = rows[_i::_n]   # several instances: the Epode vLLM path is CPU-bound per instance
llm = LLM(a.export, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1234,
          max_num_seqs=1024, max_num_batched_tokens=32768, enable_prefix_caching=True)   # 6 samples share the prompt; default 256 seqs left the B300 at ~35%
tok = llm.get_tokenizer()
sp = SamplingParams(n=a.n, temperature=0.8, top_p=0.95, max_tokens=1536, seed=1234, stop_token_ids=stop)
outs = llm.generate([{'prompt_token_ids': CF.prompt_ids(K, r['messages'], enc)[-2500:]} for r in rows], sp)
with open(a.out, 'w') as fo:
    for r, o in zip(rows, outs):
        r['samples'] = [dict(text=tok.decode(list(c.token_ids), skip_special_tokens=True).strip(), finish=c.finish_reason) for c in o.outputs]
        fo.write(json.dumps(r, ensure_ascii=False) + '\n')
print('DPO3M_SAMPLED', len(rows), flush=True)
