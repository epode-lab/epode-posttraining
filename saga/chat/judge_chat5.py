"""Chat-quality preference pairs for Saga Chat v2 (2026-11-28). For each conversation (teacher context up to the last user turn):
candidates = the teacher's reply (Qwen3.8-Flash-Next) + Saga Chat's own samples. A reward judge rates every candidate 1-10 in
context: Qwen3.6-35B-A3B, deliberately NOT the evaluation judge (Qwen3.8-27B, chat_eval.py) and not the teacher, so the policy is
not tuned to the grader it is measured with. Rubric = the evaluation criteria (helpful / correct, emotionally attuned, natural,
the user's language, appropriate length; mistakes, repetition, wrong language are serious faults).
Pair: chosen = the best-rated candidate (>= 7, ended by itself), rejected = Saga's lowest-rated own sample, needing a gap >= 2.
usage: judge_chat5.py SAMPLES.jsonl PAIRS.jsonl [--judge DIR] [--util 0.8]      (/opt/vllm-q38b-venv)"""
import argparse, json, re
from collections import Counter
RUB = """You are an expert evaluator of AI assistants. Below is a conversation, then ONE candidate reply to the last user message.
Rate the candidate reply from 1 to 10 for: helpfulness and factual / logical correctness; emotional attunement where the user
shares feelings (sincere and specific, not syrupy, preachy or formulaic); naturalness (sounds like a thoughtful human, not robotic
boilerplate, needless lists or disclaimers); replying in the user's language; appropriate length (do not reward length itself).
Mistakes, repetition, incoherence or the wrong language are serious faults.

=== Conversation ===
{conv}

=== Candidate reply ===
{reply}

Write one sentence of justification, then "Rating: [[X]]" with X from 1 to 10."""


def show(msgs): return '\n\n'.join(f"[{'User' if m['role'] == 'user' else 'Assistant'}]: {m['content']}" for m in msgs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--judge', default='/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4'); ap.add_argument('--util', type=float, default=0.8); a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    from vllm import LLM, SamplingParams
    llm = LLM(a.judge, gpu_memory_utilization=a.util, max_model_len=16384, seed=1234, enable_prefix_caching=True, limit_mm_per_prompt={'image': 0, 'video': 0})
    sp = SamplingParams(temperature=0.0, max_tokens=200)
    reqs, idx = [], []
    for i, r in enumerate(rows):
        cands = [dict(text=r['teacher'], finish='stop', who='teacher')] + [dict(s, who='self') for s in r['samples']]
        r['cands'] = cands
        for j, c in enumerate(cands):
            reqs.append([{'role': 'user', 'content': RUB.format(conv=show(r['messages']), reply=c['text'] or '(empty)')}]); idx.append((i, j))
    outs = llm.chat(reqs, sp, use_tqdm=True, chat_template_kwargs={'enable_thinking': False})
    for (i, j), o in zip(idx, outs):
        m = re.findall(r'Rating:\s*\[\[(\d+(?:\.\d+)?)\]\]', o.outputs[0].text)
        rows[i]['cands'][j]['score'] = float(m[-1]) if m else None
    st = Counter()
    with open(a.out, 'w') as fo:
        for r in rows:
            cs = [c for c in r['cands'] if c['score'] is not None]; own = [c for c in cs if c['who'] == 'self']
            st['convs'] += 1; st[r['lang'] + ':convs'] += 1
            if own: st['self_sum'] += sum(c['score'] for c in own) / len(own); st['self_n'] += 1
            t = [c for c in cs if c['who'] == 'teacher']
            if t: st['teacher_sum'] += t[0]['score']; st['teacher_n'] += 1
            good = [c for c in cs if c['finish'] == 'stop' and c['score'] >= 7]
            if not good or not own: st['no_pair'] += 1; continue
            c = max(good, key=lambda x: (x['score'], x['who'] == 'self', -len(x['text'])))
            b = min(own, key=lambda x: (x['score'], -len(x['text'])))
            if c['score'] - b['score'] < 2 or c is b: st['small_gap'] += 1; continue
            fo.write(json.dumps(dict(id=r['id'], src=f'chatq_{r["lang"]}', kind='chat_quality', messages=r['messages'], chosen=c['text'], rejected=b['text'],
                                     rejected_cut=b['finish'] != 'stop', chosen_who=c['who'], scores=[c['score'], b['score']]), ensure_ascii=False) + '\n')
            st['pairs'] += 1; st[r['lang'] + ':pairs'] += 1; st['chosen_' + c['who']] += 1
    st['self_mean'] = round(st.pop('self_sum') / max(1, st.pop('self_n')), 2); st['teacher_mean'] = round(st.pop('teacher_sum') / max(1, st.pop('teacher_n')), 2)
    print('CHAT5_PAIRS', json.dumps(st), flush=True)


if __name__ == '__main__':   # vLLM starts its engine with spawn: the main module must be import-safe
    main()
