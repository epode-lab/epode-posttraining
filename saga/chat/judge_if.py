"""Check on-policy samples against their IFEval-style constraints and build instruction-following preference pairs
(2026-11-28, Saga Chat v4. Program checks, no judge model:
  each prompt carries instruction_id_list / kwargs (build_n3.py format); a reply passes when every instruction's
  check_following() is true (strict, the same registry lm-eval IFEval uses)
Per prompt with at least one passing and one failing reply: chosen = the shortest passing reply that ended by itself,
rejected = a failing reply (prefer one that ended by itself: the model's own confident mistake; else a cut-off one).
Output rows are train_dpo.py pairs.  Run with /opt/vllm-venv/bin/python (lm_eval).
usage: judge_if.py SAMPLES.jsonl PAIRS.jsonl     prints IF_PAIRS {...}"""
import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from lm_eval.tasks.ifeval import instructions_registry as IR
IN, OUT = sys.argv[1:3]


def passes(r, text):
    prompt = r['messages'][-1]['content']
    for iid, kw in zip(r['instruction_id_list'], r['kwargs']):
        inst = IR.INSTRUCTION_DICT[iid](iid)
        inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = inst.get_instruction_args()
        if args and 'prompt' in args: inst.build_description(prompt=prompt)
        try:
            if not (text.strip() and inst.check_following(text)): return False
        except Exception: return False
    return True


def judge(r): return [passes(r, s['text']) for s in r['samples']]


if __name__ == '__main__':
    rows = [json.loads(l) for l in open(IN)]; st = Counter()
    with ProcessPoolExecutor(64) as ex: res = list(ex.map(judge, rows, chunksize=64))
    with open(OUT, 'w') as fo:
        for r, js in zip(rows, res):
            k = r['kind']; S = r['samples']
            good = [s for s, v in zip(S, js) if v and s['finish'] == 'stop']; bad = [s for s, v in zip(S, js) if not v]
            st[k + ':prompts'] += 1; st[k + ':pass_sum'] += sum(js) / max(1, len(js))
            if not good: st[k + ':none_pass'] += 1; continue
            if not bad: st[k + ':all_pass'] += 1; continue
            c = min(good, key=lambda s: len(s['text']))
            b = sorted(bad, key=lambda s: (s['finish'] != 'stop', -len(s['text'])))[0]
            fo.write(json.dumps(dict(id=r['id'], src=f'onpolicy_{k}', kind='if_pass_vs_fail', messages=r['messages'], chosen=c['text'],
                                     rejected=b['text'], rejected_cut=b['finish'] != 'stop'), ensure_ascii=False) + '\n')
            st[k + ':pairs'] += 1
    for k in {x.split(':')[0] for x in st}:
        if st[k + ':prompts']: st[k + ':mean_pass'] = round(st[k + ':pass_sum'] / st[k + ':prompts'], 3); del st[k + ':pass_sum']
    print('IF_PAIRS', json.dumps(st), flush=True)
