"""Re-judge dropped samples with the current gates of distill_gen_en.py (2026-11-27): samples that were dropped as 'loop' / 'noend'
by gate versions that misread templated headings ("**Common Misconception & Correction:**" x5) are re-checked; the ones that pass
now are written in the generator's record format (response = cleaned text, text = training text) so they can join the phase file.
usage: recover_drops.py OUT.jsonl.drops RECOVERED.jsonl      prints RECOVER {task: n}"""
import json, sys
from collections import Counter
sys.argv, (IN, OUT) = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0'], sys.argv[1:3]
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
X = lambda t: type('O', (), dict(text=t, finish_reason='stop'))()
got = Counter()
with open(OUT, 'w') as fo:
    for l in open(IN):
        r = json.loads(l)
        if r['why'] not in ('loop', 'noend'): continue
        dg['TASK'] = r['task']; it = dict(prompt=r['prompt'], gold=r.get('gold'), fn=r.get('fn'), lang='en')
        if dg['keep'](it, X(r['text'])): continue
        resp = dg['clean_tail'](r['text'].strip())
        fo.write(json.dumps(dict(id=f"{r['task']}-rec-{got[r['task']]}", task=r['task'], src='recovered', lang='en', prompt=r['prompt'],
                                 response=resp, text=dg['training_text'](it, resp), **({'gold': r['gold']} if r.get('gold') else {})),
                            ensure_ascii=False) + '\n')
        got[r['task']] += 1
print('RECOVER', json.dumps(got), flush=True)
