"""Second-chance decontamination for N3 rows (2026-11-27). decon_chat.py removed 13,418 ifhard / 924 iflang / 1,453 mt rows whose
only match was IFEval -- through the constraint sentences, which are the IFEval instruction-registry templates themselves
("Your answer must contain exactly 5 bullet points ..."), the same text every IFEval prompt carries. A removed row is re-checked
with the constraint text taken out of its user turn(s) (base question and the assistant reply stay): build_n3.py appended the
constraints after '\\n\\n', build_n3_mt2.py after the follow-up sentence. Rows that still match anything stay removed.
usage: n3_recheck.py prep KIND OUT_STRIPPED.jsonl | n3_recheck.py merge KIND STRIPPED_CLEAN.jsonl   (KIND: ifhard iflang mt)"""
import json, sys
sys.path.insert(0, '/opt/saga_loop/code')
M = '/opt/saga_chat/data/mix'; cmd, kind = sys.argv[1], sys.argv[2]
FU = ['Can you explain that more simply, as if to a 12-year-old?', 'Give one concrete real-world example that illustrates your answer.',
      'What is the most common misconception about this, and why is it wrong?', 'Walk me through the reasoning step by step.',
      'Summarize your answer in three key points.', 'Now make the strongest brief case for the opposite view.',
      'Rewrite your answer as a short, friendly email to a colleague.', 'Write one quiz question (with its answer) that tests the main idea of your answer.',
      'Which part of your answer is the least certain, and how could someone check it?', 'Shorten your answer to its essential idea.',
      'How would you explain this to an expert instead?', 'Turn your answer into a short how-to checklist.']


def strip(r):
    ms = [dict(m) for m in r['messages']]
    if kind in ('ifhard', 'iflang'):
        ms[0]['content'] = ms[0]['content'].rsplit('\n\n', 1)[0]
    else:
        for m in ms[1:]:
            if m['role'] == 'user':
                for f in FU:
                    if m['content'].startswith(f): m['content'] = f
    return dict(r, messages=ms)


rem = [json.loads(l) for l in open(f'{M}/v6_n3_{kind}.clean.jsonl.removed.jsonl')]
if cmd == 'prep':
    with open(sys.argv[3], 'w') as fo:
        n = 0
        for r in rem:
            m = r.get('decon_hit') or r.get('matched') or {}
            sets = set(m) if isinstance(m, (list, dict)) else {str(m)}
            if sets and sets != {'IFEval'}: continue
            fo.write(json.dumps(strip(r), ensure_ascii=False) + '\n'); n += 1
    print('RECHECK_PREP', kind, n, 'of', len(rem))
else:
    ok = {json.loads(l)['id'] for l in open(sys.argv[3])}
    byid = {r['id']: r for r in rem}
    with open(f'{M}/v6_n3_{kind}.clean.jsonl', 'a') as fo:
        for i in ok:
            r = dict(byid[i]); [r.pop(k, None) for k in ('decon_hit', 'matched')]
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('RECHECK_MERGED', kind, len(ok))
