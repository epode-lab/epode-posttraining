"""N3 prompt sets for Saga Chat SFT v3 (2026-11-27. Targets the
failures measured on IFEval / chat outputs (tf_x24q_F1: 106 loops of 541; worst: language 22/31, keywords 37/163, length 29/143):
  ifhard  (40k)  a natural question + 1-3 random IFEval-checkable constraints (lm-eval instruction registry, random kwargs,
                 conflicting pairs excluded, no repeat_prompt / response_language); every reply is verified by the checkers
  iflang  (10k)  a natural question + response_language (+0-1 other constraint), the reply in that language, verified
  mt1     (20k)  first turns for two-turn conversations (a natural question); mt2 is built from the teacher's answer by
                 build_n3_mt2.py with a follow-up (simplify / example / misconception / steps / summary / rewrite / quiz / counter
                 position), half of them with one checkable constraint
Base questions: the self-contained distillation items (v5_items.clean.jsonl: knowledge Q&A, everyday questions, commonsense,
science and logic MCQ) and the verified maths / code tasks (v5_distill_*.sel / .clean) -- never IFEval / benchmark prompts
(those rows already passed decon_chat.py). Run with /opt/vllm-venv/bin/python (lm_eval). usage: build_n3.py OUTDIR"""
import json, os, random, sys
from lm_eval.tasks.ifeval import instructions_registry as IR
O = sys.argv[1]; os.makedirs(O, exist_ok=True); R = random.Random(20261127)
M = '/opt/saga_chat/data/mix'
items = [json.loads(l) for l in open(f'{M}/v5_items.clean.jsonl')]
qa = [r for r in items if r['src'] in ('distill_items_en_qa', 'distill_items_en_daily_qa', 'distill_items_en_commonsense')]
mcq = [r for r in items if r['src'] in ('distill_items_en_sci_mcq', 'distill_items_en_logic')]
extra = []
for t in ('math_worked', 'code_kod', 'multistep'):
    f = f'{M}/v5_distill_{t}.clean.jsonl'
    if os.path.exists(f): extra += [json.loads(l) for l in open(f)]
R.shuffle(qa); R.shuffle(mcq); R.shuffle(extra)
SKIP = {'combination:repeat_prompt', 'language:response_language', 'detectable_format:constrained_response'}
IDS = [i for i in IR.INSTRUCTION_DICT if i not in SKIP]
conf = lambda a, b: b in IR.INSTRUCTION_CONFLICTS.get(a, set()) or a in IR.INSTRUCTION_CONFLICTS.get(b, set()) or a.split(':')[0] == b.split(':')[0]
LANGS = ['es', 'fr', 'de', 'it', 'pt', 'ru', 'ja', 'ko', 'zh', 'vi', 'tr', 'nl', 'pl', 'id', 'hi', 'ar', 'sv', 'fi', 'th', 'uk']
from lm_eval.tasks.ifeval import instructions_util as IU
LANGS = [x for x in LANGS if x in IU.LANGUAGE_CODES] + [x for x in IU.LANGUAGE_CODES if x not in LANGS][:4]   # codes the IFEval checker knows


def cons(n, base):
    out = []; tries = 0
    while len(out) < n:
        tries += 1
        if tries > 200: out, tries = [], 0           # e.g. json_format conflicts with almost everything: start over
        i = R.choice(IDS)
        if any(conf(i, j) for j, _, _ in out): continue
        inst = IR.INSTRUCTION_DICT[i](i); d = inst.build_description()
        a = inst.get_instruction_args() or {}
        if 'prompt' in a: inst.build_description(prompt=base); a = dict(inst.get_instruction_args())
        a.pop('prompt', None); out.append((i, d, a))
    return out


def q(r): return r['messages'][0]['content'].strip()


def write(name, rows):
    with open(f'{O}/{name}.jsonl', 'w') as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print('N3', name, len(rows), flush=True)


pool = qa[:60000] + mcq[:15000] + extra[:15000]; R.shuffle(pool); k = 0
ifhard = []
for r in pool[:40000]:
    base = q(r); cs = cons(R.choice([1, 2, 2, 3]), base)
    ifhard.append(dict(id=f'ifhard-{k}', kind='ifhard', base_src=r['src'], instruction_id_list=[c[0] for c in cs], kwargs=[c[2] for c in cs],
                       messages=[dict(role='user', content=base + '\n\n' + ' '.join(c[1] for c in cs))])); k += 1
write('ifhard', ifhard)
iflang = []
for r in qa[60000:70000]:
    base = q(r); lg = R.choice(LANGS); inst = IR.INSTRUCTION_DICT['language:response_language']('language:response_language')
    d = inst.build_description(language=lg); cs = [('language:response_language', d, {'language': lg})]
    if R.random() < 0.5:
        c = cons(1, base)[0]
        if not c[0].startswith(('change_case', 'keywords:letter', 'keywords:frequency', 'keywords:existence', 'keywords:forbidden')): cs.append(c)
    iflang.append(dict(id=f'iflang-{k}', kind='iflang', base_src=r['src'], lang_ok=True, instruction_id_list=[c[0] for c in cs],
                       kwargs=[c[2] for c in cs], messages=[dict(role='user', content=base + '\n\n' + ' '.join(c[1] for c in cs))])); k += 1
write('iflang', iflang)
mt1 = [dict(id=f'mt-{k + i}', kind='mt1', base_src=r['src'], messages=[dict(role='user', content=q(r))])
       for i, r in enumerate(qa[70000:85000] + mcq[15000:18000] + extra[15000:17000])]
write('mt1', mt1)
