#!/usr/bin/env python3
"""Long SFT / preference sets -> Saga chat records with tok17 lengths, decontaminated, split by length bucket.

Inputs (/data/pt/lcdata/data/sft_raw/, fetched by lc_fetch_long_sft.py):
  LongAlign-10k  messages                       LongWriter-6k  messages
  LongCite-45k   prompt / response (citations)  LongAlpaca-12k instruction / output
  LongReward-10k sft.jsonl (context, query, answer) and dpo-{glm4-9b,llama3.1-8b}.jsonl (context, query, win/lose_response)
User turn for the (context, query) sets = context + "\n\n" + query (LongReward's own concatenation order).

Filters (counted per set in the report): empty / missing answer; assistant self-identity of another model (GLM, ChatGLM,
Zhipu, 智谱, Llama, Meta AI, "As an AI developed by"); 13-gram decontamination on the whole conversation (lc_common.Decon:
any short-benchmark hit or >= 20 long-benchmark grams -> drop; SFT records are never cut, only kept or dropped);
answer longer than 16K tok17. Lengths: rendered Saga chat tokens (EOT + per turn role id + "\n" + content + END + "\n" +
assistant header), measured with tok17 exactly as dpo_train.py renders.
Outputs (/data/pt/lcdata/data/sft/):
  sft_<set>.jsonl            {"id","src","lang","messages","n_tok","n_prompt","n_answer","bucket"}   (SFT, all buckets)
  pairs_<set>.jsonl          dpo_train.py pairs {"id","kind","messages"(up to the last user turn),"chosen","rejected"}
                             (SFT sets: rejected = a short dummy, as saga_math/sd_mix.py; LongReward DPO: real rejected)
  SFT_REPORT.json            per set: rows in / dropped by reason / kept per bucket / zh share / token percentiles
Buckets: le8k, le16k, le32k, le64k, le128k, gt128k (by n_tok).
"""
import json, os, re, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lc_common as C

RAW = '/data/pt/lcdata/data/sft_raw'; OUT = '/data/pt/lcdata/data/sft'
DUMMY = 'I am not sure.'
ID_BAD = re.compile(r'ChatGLM|GLM-4|智谱|Zhipu|清华大学KEG|(?:developed|created|trained) by (?:OpenAI|Meta AI|Zhipu|Tsinghua)'
                    r'|As an AI (?:language model )?developed by|我是.{0,12}(?:训练|开发)的(?:人工智能|AI|语言模型)')
BUCKETS = [(8192, 'le8k'), (16384, 'le16k'), (32768, 'le32k'), (65536, 'le64k'), (131072, 'le128k')]
CJK = re.compile(r'[㐀-鿿]')


def bucket(n):
    for lim, name in BUCKETS:
        if n <= lim:
            return name
    return 'gt128k'


def lang(text):
    s = text[:20000]
    return 'zh' if len(CJK.findall(s)) > 0.15 * max(1, len(s.replace(' ', ''))) else 'en'


def rows_of(name):
    d = f'{RAW}/{name}'
    if name in ('LongAlign-10k', 'LongWriter-6k'):
        for i, l in enumerate(open(f'{d}/long.jsonl')):
            r = json.loads(l); yield f'{name}-{i}', 'sft', r['messages'], None
    elif name == 'LongCite-45k':
        for i, l in enumerate(open(f'{d}/long.jsonl')):
            r = json.loads(l); yield f'{name}-{i}', 'sft', [dict(role='user', content=r['prompt']), dict(role='assistant', content=r['response'])], None
    elif name == 'LongAlpaca-12k':
        for i, r in enumerate(json.load(open(f'{d}/LongAlpaca-12k.json'))):
            yield f'{name}-{i}', 'sft', [dict(role='user', content=r['instruction']), dict(role='assistant', content=r['output'])], None
    elif name == 'LongReward-10k':
        for l in open(f'{d}/sft.jsonl'):
            r = json.loads(l); u = (r.get('context') or '') + '\n\n' + (r.get('query') or '')
            yield f'{name}-sft-{r["idx"]}', 'sft', [dict(role='user', content=u), dict(role='assistant', content=r.get('answer') or '')], None
        for f in ('dpo-glm4-9b', 'dpo-llama3.1-8b'):
            for l in open(f'{d}/{f}.jsonl'):
                r = json.loads(l); u = (r.get('context') or '') + '\n\n' + (r.get('query') or '')
                yield f'{name}-{f}-{r["idx"]}', 'dpo', [dict(role='user', content=u), dict(role='assistant', content=r.get('win_response') or '')], r.get('lose_response') or ''


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = C.Tok17(); dec = C.Decon(os.environ.get('LC_DECON', '/data/pt/lcdata/data/decon/index_lc13.npz'))
    nl = len(tok.encode('\n'))
    rep = {}
    for name in ('LongAlign-10k', 'LongCite-45k', 'LongWriter-6k', 'LongReward-10k', 'LongAlpaca-12k'):
        st = collections.Counter(); lens = collections.defaultdict(list); zh = collections.Counter()
        fs = open(f'{OUT}/sft_{name}.jsonl', 'w'); fp = open(f'{OUT}/pairs_{name}.jsonl', 'w')
        for rid, kind, msgs, rejected in rows_of(name):
            st[f'in_{kind}'] += 1
            msgs = [dict(role=m['role'], content=(m.get('content') or '').strip()) for m in msgs if m.get('role') in ('system', 'user', 'assistant')]
            if not msgs or msgs[-1]['role'] != 'assistant' or not msgs[-1]['content'] or any(not m['content'] for m in msgs):
                st['drop_empty'] += 1; continue
            ans = msgs[-1]['content']
            if ID_BAD.search(ans) or (rejected is not None and not rejected.strip()):
                st['drop_identity_or_badpair'] += 1; continue
            text = '\n'.join(m['content'] for m in msgs)
            act, _, info = dec.check_text(text)
            if info and (info['hits_short'] > 0 or info['hits_long'] >= 20):
                st['drop_decon'] += 1; st.update(f'decon_bench:{b}' for b in info['bench'][:2]); continue
            n_msg = [len(tok.encode(m['content'])) for m in msgs]
            n_tok = 1 + sum(1 + nl + n + 1 + nl for n in n_msg) + 1 + nl      # trailing assistant header of the next turn excluded
            n_ans = n_msg[-1]
            if n_ans > 16384:
                st['drop_answer_gt16k'] += 1; continue
            b = bucket(n_tok); lg = lang(text)
            st[f'kept_{kind}'] += 1; st[f'kept_{kind}_{b}'] += 1; zh[lg] += 1; lens[kind].append(n_tok)
            if kind == 'sft':
                fs.write(json.dumps(dict(id=rid, src=name, lang=lg, messages=msgs, n_tok=n_tok, n_prompt=n_tok - n_ans, n_answer=n_ans, bucket=b), ensure_ascii=False) + '\n')
            fp.write(json.dumps(dict(id=rid, kind=f'{name}:{kind}', lang=lg, n_tok=n_tok, bucket=b, messages=msgs[:-1], chosen=ans,
                                     rejected=rejected.strip() if rejected is not None else DUMMY), ensure_ascii=False) + '\n')
        fs.close(); fp.close()
        pct = {k: dict(zip(('p10', 'p50', 'p90', 'max'), [int(x) for x in np.percentile(v, [10, 50, 90, 100])])) for k, v in lens.items() if v}
        rep[name] = dict(stats=dict(st), zh_share=round(zh['zh'] / max(1, sum(zh.values())), 3), tok_percentiles=pct,
                         tokens_total={k: int(sum(v)) for k, v in lens.items()})
        print(name, json.dumps(rep[name], ensure_ascii=False)[:900], flush=True)
    json.dump(rep, open(f'{OUT}/SFT_REPORT.json', 'w'), indent=1, ensure_ascii=False)
    print('SFT_DONE', flush=True)


if __name__ == '__main__':
    main()
