"""Second turns for the N3 two-turn conversations (2026-11-27): from mt1 outputs (user question + verified teacher answer) build the
follow-up user turn. Follow-ups test what MT-Bench turn 2 tests: revising one's own answer under a new requirement. Half get one
IFEval-checkable constraint (verified on the turn-2 reply). Run with /opt/vllm-venv/bin/python. usage: build_n3_mt2.py MT1_OUT MT2_IN"""
import json, random, sys
from lm_eval.tasks.ifeval import instructions_registry as IR
IN, OUT = sys.argv[1:]; R = random.Random(27)
FU = ['Can you explain that more simply, as if to a 12-year-old?', 'Give one concrete real-world example that illustrates your answer.',
      'What is the most common misconception about this, and why is it wrong?', 'Walk me through the reasoning step by step.',
      'Summarize your answer in three key points.', 'Now make the strongest brief case for the opposite view.',
      'Rewrite your answer as a short, friendly email to a colleague.', 'Write one quiz question (with its answer) that tests the main idea of your answer.',
      'Which part of your answer is the least certain, and how could someone check it?', 'Shorten your answer to its essential idea.',
      'How would you explain this to an expert instead?', 'Turn your answer into a short how-to checklist.']
OKC = ['length_constraints:number_words', 'length_constraints:number_sentences', 'detectable_format:number_bullet_lists', 'detectable_format:title',
       'change_case:english_lowercase', 'punctuation:no_comma', 'startend:end_checker', 'detectable_content:postscript',
       'detectable_format:number_highlighted_sections', 'keywords:existence', 'startend:quotation', 'length_constraints:number_paragraphs']
n = 0
with open(OUT, 'w') as fo:
    for l in open(IN):
        r = json.loads(l); fu = R.choice(FU); ids, kws = [], []
        if R.random() < 0.5:
            i = R.choice(OKC); inst = IR.INSTRUCTION_DICT[i](i); d = inst.build_description(); a = dict(inst.get_instruction_args() or {})
            a.pop('prompt', None); fu = fu + ' ' + d; ids, kws = [i], [a]
        r.update(kind='mt2', instruction_id_list=ids, kwargs=kws); r['messages'] = r['messages'] + [dict(role='user', content=fu)]
        fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('MT2_BUILT', n)
