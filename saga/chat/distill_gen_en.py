"""English-first distillation tasks (2026-11-26)
还有指令遵循，通用知识，数学+代码，以及 gpqa 高级的 benchmark，语义理解").
x24q base gaps (final27/full27.jsonl): MMLU 55.4, MMLU-Pro 32.9, GSM8K 65.2, HumanEval 35.4 / HE+ 29.3, MBPP 45.0, ARC-C 49.5,
OBQA 45.2, WinoGrande 65.8, BoolQ 82.3.  Tasks (all English; every task that has a gold answer is verified):
  knowledge   en_textbook, en_qa, en_notes, en_mcq   (rewrites of real documents; from distill_gen.py)          -> MMLU / MMLU-Pro
  en_sci_mcq  graduate-level multi-step science MCQ written from science documents, with worked explanation   -> GPQA / MMLU-Pro STEM
  en_multihop multi-step knowledge reasoning questions with explicit reasoning chains                         -> MMLU-Pro, BBH, semantic
  en_concepts concept deep-dives (definition, intuition, example, links, misconception)                    -> MMLU / general knowledge
  en_logic    BIG-Bench-Hard-style deduction / ordering items with full derivations                         -> BBH, logic
  en_howto / en_daily_qa / en_commonsense  everyday knowledge: practical guides (cos_wikihow), everyday Q&A, PIQA / SIQA /
              HellaSwag-style commonsense items from everyday stories                                  -> PIQA, HellaSwag, SIQA, CSQA
  code_kod    Python solutions for KodCode problems (kodcode_text, ~570k) - parses and defines a function/class -> code
  en_reading  reading-comprehension exercise (main idea, inference, vocabulary in context, true/false/not given) -> BoolQ, semantic
  math_worked worked solutions; the \\boxed answer is checked against the gold with Math-Verify afterwards (verify_math.py);
              noisy sources removed (synthetic_amc, proofs, placeholder golds), olympiads/aops_forum only with short clean golds                    -> GSM8K / MATH
  multistep   multi-step arithmetic word problems (English rows of multistep_60k), final number checked          -> GSM8K
  sem_nli     premise/hypothesis and other semantic multiple-choice items (English rows of r16_sem_v2), letter checked -> NLI / WinoGrande
  code_sol    Python solutions with explanation for r17_code problems; kept only if the code block parses and defines the function
                                                                                                                  -> HumanEval / MBPP
  (multistep / sem_nli / code_sol / if_follow cycle over their source when N exceeds it: several verified samples per item)
  if_follow   answers to the 60k IFEval-style constraint prompts (if_prompts_60k); all constraints are verified afterwards with the
              IFEval checkers (verify_if.py, /opt/vllm-venv has lm_eval)                                         -> IFEval
Imported by distill_gen2_en.py, which only uses the part above "IT = items()" (prompts, sources, filters). Each item carries the
prompt; the generator writes {id, task, src, lang, prompt, response, text} where text is the training string."""
import ast, glob, json, os, random, re, sys
TASK, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 26
K = '/opt/saga_loop/kshards'; K2 = '/opt/saga_loop/kshards2'; BIG = '/opt/saga_loop/data/big'
SRC = {'en': ['fineweb_edu', 'wiki_en', 'knowhq', 'nemo_hq_med', 'stackexchange', 'cos_textbooks'],
       'sci': ['cos_textbooks', 'knowhq', 'wiki_en', 'nemo_hq_med'],
       'howto': ['cos_wikihow', 'stackexchange'], 'daily': ['cos_wikihow', 'cos_web', 'fineweb_edu'],
       'story': ['cos_stories', 'cos_wikihow'], 'code': ['kodcode_text']}
DOCLEN = {'code': (300, 6000)}                       # coding problems are short; documents 1500-9000 chars
EN = {
 'en_textbook': 'Rewrite the following document as a clear, information-dense textbook section for university students. Keep every fact, '
                'explain the key concepts and the reasoning behind them, and use headings or lists where they help. Do not add facts that '
                'are not supported by the document. Output only the textbook section.\n\n',
 'en_qa': 'Read the document and write 6 to 10 diverse question-answer pairs that test real understanding of its facts, concepts, causes '
          'and consequences (not trivia about wording). Each answer must be self-contained, correct, and explain briefly why. Format each '
          'pair as "Q: ..." on one line and "A: ..." on the next. Output only the pairs.\n\n',
 'en_notes': 'Turn the document into a concise, well-organized study note: key definitions, facts, numbers, dates, mechanisms, '
             'cause-effect relations and how the ideas connect. Use headings and bullet points. Output only the note.\n\n',
 'en_mcq': 'Write 4 challenging multiple-choice questions (options A, B, C, D, exactly one correct) that test understanding of the '
           'document. After each question give "Answer: X" and a 1-3 sentence explanation of why it is right and the others are wrong. '
           'Output only the questions.\n\n',
 'en_sci_mcq': 'Using the scientific content of the document as a starting point, write 3 difficult graduate-level multiple-choice '
               'questions (options A to J, exactly one correct). Each question must require several reasoning steps or a short '
               'calculation that combines principles, not recall of a single sentence; distractors must be plausible mistakes. After '
               'each question write a step-by-step solution and end it with "Answer: X". Only use science that is correct and standard. '
               'Output only the questions and solutions.\n\n',
 'en_multihop': 'Write 5 questions about the document that each need several reasoning steps: combine at least two separate facts '
                'from different parts of it, follow a chain of 2-4 inferences, or apply its knowledge to a new concrete situation. For '
                'each question give a numbered step-by-step reasoning chain in which every step states the fact or rule it uses, then '
                '"Answer: ...". Use only what the document supports plus standard general knowledge.\n\n',
 'en_concepts': 'Identify the 4 to 6 most important concepts in the document. For each concept give: a precise definition; the '
                'intuition behind it; a concrete worked example; how it connects to the other concepts; and one common '
                'misconception with its correction. Be accurate and specific; do not invent facts.\n\n',
 'en_logic': 'Write 4 deductive-reasoning items inspired by the document (BIG-Bench-Hard style): each gives a short set of premises '
             '(facts from the document or clearly stated hypothetical rules), then asks which of options A to E must follow, or orders '
             'events / objects under the stated constraints. After each item write a step-by-step derivation that checks every option '
             'and end with "Answer: X". Every item must have exactly one correct option.\n\n',
 'en_howto': 'Turn the document into a practical, accurate how-to guide for an ordinary person: what you need, numbered steps, '
             'useful tips and rules of thumb (with concrete numbers where they matter), safety warnings, and the most common '
             'mistakes and how to avoid them. Finish with 3 quick self-check questions and their answers.\n\n',
 'en_commonsense': 'Using the everyday situations in the document as inspiration, write 6 commonsense reasoning items: 2 physical '
                   '(the best way to achieve a goal with everyday objects), 2 social (why a person acted, how they feel, or what they '
                   'will do next), and 2 "what happens next" continuations of a realistic scene. Each item has options A to D with '
                   'exactly one sensible answer, then "Answer: X" and a one-sentence explanation based on everyday physical or social '
                   'commonsense.\n\n',
 'en_daily_qa': 'Write 8 practical questions an ordinary person might ask about the topic of the document or closely related everyday '
                'matters (health, money, home, cooking, travel, safety, technology use, etiquette, work or school), each followed by '
                'a clear, accurate and concrete answer with useful numbers, rules of thumb or steps. Format as "Q: ..." and "A: ...". '
                'Do not give unsafe advice; say when a professional should be consulted.\n\n',
 'en_reading': 'Write a reading-comprehension exercise for the passage below: first restate the passage faithfully in 1-2 short '
               'paragraphs, then 5 questions - one on the main idea, one inference, one vocabulary-in-context, one "True, False or Not '
               'given" judgement of a statement, and one that connects two different parts of the passage. Finish with "Answer key:" and '
               'for each question the answer and a one-sentence justification that points to the passage.\n\n'}
MATH = ('Solve the problem step by step. Explain each step clearly so a student can follow the reasoning, check the result, and end with '
        '"The final answer is $\\boxed{...}$." If the problem lists answer choices, the box must contain only the letter of the correct '
        'choice.\n\nProblem: ')
MULTI = '\n\nSolve it step by step, showing each intermediate result, and end with "So the answer is N." where N is the final number.'
CODE = ('\n\nWrite a correct and efficient Python solution. First explain the approach and its time complexity in a few sentences, then '
        'give the complete implementation in a single ```python code block, matching the required function signature exactly.')
IFSYS = ("You are a precise, helpful assistant. Follow every formatting and content constraint in the user's message exactly, while "
         "still answering the request well and naturally. Do not mention the constraints.")
R = random.Random(SEED)
ascii_ratio = lambda s: sum(c < '\x80' for c in s) / max(1, len(s))
CJK = re.compile(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]')
english = lambda s: not CJK.search(s) and ascii_ratio(s) > 0.9   # source rows: no CJK at all (some code rows ask for a Chinese explanation)


def msgs(r):
    m = r['messages']
    return eval(m) if isinstance(m, str) else m        # the prepared files store the message list as a Python repr


def docs(kind):
    """Documents of 1500-9000 characters from the cleaned text shards, round-robin over sources, shuffled per source."""
    pools = []
    for s in SRC[kind]:
        fs = sorted(glob.glob(f'{K}/{s}/*.jsonl') + glob.glob(f'{K2}/{s}/*.jsonl')); R.shuffle(fs)
        if fs: pools.append((s, fs))
    its = [(s, iter(fs)) for s, fs in pools]; buf = {s: [] for s, _ in pools}
    while its:
        for s, it in list(its):
            while len(buf[s]) < 64:
                f = next(it, None)
                if f is None: break
                rows = []
                with open(f) as fh:
                    for i, l in enumerate(fh):
                        if i % 7: continue                          # sample 1/7 of each shard for spread
                        try: t = json.loads(l).get('text', '')
                        except Exception: continue
                        lo, hi = DOCLEN.get(kind, (1500, 9000))
                        if lo <= len(t) <= hi: rows.append(t)
                R.shuffle(rows); buf[s].extend(rows)
            if not buf[s]: its.remove((s, it)); continue
            yield s, buf[s].pop()


def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]


norm = lambda s: re.sub(r'[\s\$\\{}()\.,]|\\text|dfrac|frac', '', str(s)).lower()
ANS_NUM = re.compile(r'answer is\s*\$?\\?(?:boxed\{)?\s*(-?[\d,]*\.?\d+)', re.I)
ANS_LET = re.compile(r'answer is\s*\**\(?([A-J])\b|^\**\(?([A-J])[\.\)]\s', re.I | re.M)


def letter(t):
    m = list(ANS_LET.finditer(t))
    return (m[-1].group(1) or m[-1].group(2)).upper() if m else None


# math source cleanup (probe 2026-11-26: synthetic_amc kept 4-7% with golds like 'PICK_AMONG_CHOICES'; proofs have no single answer)
MATH_SKIP_SRC = {'nm_synthetic_amc'}; MATH_STRICT_SRC = {'nm_olympiads', 'nm_aops_forum'}
BAD_GOLD = re.compile(r'PICK_AMONG|proof|see (?:the )?(?:solution|explanation)|^\s*$|\\text\{(?:yes|no|true|false)\}', re.I)
PROOF = re.compile(r'\b(?:prove|show that|demonstrate that|justify)\b', re.I)


def items():
    out = []
    if TASK == 'math_worked':
        rows = [json.loads(l) for l in open(f'{BIG}/math_big.jsonl')] + [json.loads(l) for l in open(f'{BIG}/math_hard.jsonl')]
        R.shuffle(rows)
        for r in rows:
            g = boxed(r['messages'][1]['content']); q = r['messages'][0]['content']; sr = r.get('src', 'math')
            if not g or sr in MATH_SKIP_SRC or BAD_GOLD.search(g) or PROOF.search(q) or not english(q): continue
            if sr in MATH_STRICT_SRC and (len(g) > 40 or re.search(r'\\text\{[a-z]{3,}', g)): continue   # hard sources: clean short answers only
            out.append(dict(src=sr, lang='en', prompt=MATH + q, gold=g))
            if len(out) >= N: break
    elif TASK == 'multistep':
        rows = [json.loads(l) for l in open(f'{BIG}/multistep_60k.jsonl')]; R.shuffle(rows)
        for r in rows:
            m = msgs(r); q, a = m[0]['content'], m[-1]['content']; g = ANS_NUM.findall(a)
            if english(q) and g: out.append(dict(src='multistep', lang='en', prompt=q + MULTI, gold=g[-1].replace(',', '')))
            if len(out) >= N: break
    elif TASK == 'sem_nli':
        rows = [json.loads(l) for l in open(f'{BIG}/r16_sem_v2.jsonl')]; R.shuffle(rows)
        for r in rows:
            m = msgs(r); q, a = m[0]['content'], m[-1]['content']; g = letter(a)
            if english(q) and g:
                out.append(dict(src=r.get('src', 'sem'), lang='en', prompt=q + '\n\nReason briefly, then end with "So the answer is X."', gold=g))
            if len(out) >= N: break
    elif TASK == 'code_sol':
        rows = [json.loads(l) for l in open(f'{BIG}/r17_code.clean.jsonl')]; R.shuffle(rows)
        for r in rows:
            q = msgs(r)[0]['content']; fn = re.search(r'def\s+([A-Za-z_]\w*)\s*\(', q)
            if english(q) and fn: out.append(dict(src='r17_code', lang='en', prompt=q + CODE, fn=fn.group(1)))   # real coding problems only
            if len(out) >= N: break
    elif TASK == 'if_follow':
        rows = [json.loads(l) for l in open(f'{BIG}/if_prompts_60k.jsonl')]; R.shuffle(rows)
        for r in rows:
            if english(r['prompt']):
                out.append(dict(src='if_prompts_60k', lang='en', prompt=r['prompt'], system=IFSYS, if_id=r['id'],
                                instruction_id_list=r['instruction_id_list'], kwargs=r['kwargs']))
            if len(out) >= N: break
    elif TASK == 'code_kod':
        for s, t in docs('code'):
            if english(t): out.append(dict(src=s, lang='en', prompt=t.strip() + CODE))
            if len(out) >= N: break
    else:
        ins = EN[TASK]
        kind = dict(en_sci_mcq='sci', en_howto='howto', en_daily_qa='daily', en_commonsense='story').get(TASK, 'en')
        for s, t in docs(kind):
            out.append(dict(src=s, lang='en', prompt=ins + t[:6000]))
            if len(out) >= N: break
    if out and len(out) < N and TASK in ('multistep', 'sem_nli', 'code_sol', 'if_follow'):   # small sources: several samples per
        base = list(out)                                                                     # item (temperature 0.7), each verified
        while len(out) < N: out += base[:N - len(out)]
    return out


def rep_frac(t, n=4):
    w = t.split()
    g = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return 1 - len(set(g)) / max(1, len(g))


MINLEN = dict(sem_nli=20, multistep=20, if_follow=1, code_sol=80, code_kod=80)
SIGNOFF = re.compile(r'\n+\s*(?:i hope (?:this|that) helps|let me know if|feel free to|happy (?:learning|studying|coding)|good luck|hope this '
                     r'(?:helps|clarifies))[^\n]*\s*$', re.I)
ENDOK = re.compile(r'(?:[.!?)\]"\'`*|:]|\$|```)\s*$')
ANSWER_END = re.compile(r'answer\s*[:：]\s*\**\(?[A-J0-9][^\n]{0,120}$', re.I)   # "Answer: B" / "Answer: 42" is a natural end


def loop_reason(t):
    """Generation loops (the 'dead loop' failure we gate chat models on): repeated lines / sentences / long spans."""
    wordy = lambda l: len(re.findall(r'[A-Za-z]', re.sub(r'\\[A-Za-z]+', '', l))) >= 20   # separators / pure LaTeX lines are not loops
    label = lambda l: re.sub(r'[*_#>\-\s`]', '', l).endswith(':')      # template headings like '**Common Misconception:**'
    ls = [l.strip() for l in t.split('\n') if len(l.strip()) >= 25 and wordy(l) and not label(l)]
    if ls and max(ls.count(l) for l in set(ls)) >= 3: return 'loop'
    ss = [x.strip() for x in re.split(r'(?<=[.!?])\s+', t) if len(x.strip()) >= 40]
    if ss and max(ss.count(x) for x in set(ss)) >= 3: return 'loop'
    w = [t[i:i + 120] for i in range(0, max(0, len(t) - 120), 40)]        # long identical spans only: templated headings in
    if w and max(w.count(x) for x in set(w)) >= 3: return 'loop'               # structured answers are not loops
    return None


def clean_tail(t):
    """Strip chatty sign-offs so every sample stops naturally right after its content."""
    for _ in range(2): t = SIGNOFF.sub('', t).rstrip()
    return t


def keep(it, x):
    if x.finish_reason != 'stop': return 'cut'
    t = x.text.strip() if TASK == 'if_follow' else clean_tail(x.text.strip())
    if len(t) < MINLEN.get(TASK, 300): return 'short'
    if TASK != 'if_follow':
        if loop_reason(t): return 'loop'
        if rep_frac(t) > 0.2: return 'repeat'
        if not (ENDOK.search(t) or ANSWER_END.search(t)): return 'noend'
    if CJK.search(t) or ascii_ratio(t) < 0.9: return 'lang'
    if re.search(r'as an ai|i cannot|i can\'t help', t[:300], re.I): return 'refusal'
    if TASK == 'math_worked':
        if boxed(t) is None: return 'nobox'      # symbolic equivalence vs gold: verify_math.py (Math-Verify) after generation
    elif TASK == 'multistep':
        g = ANS_NUM.findall(t)
        if not g or g[-1].replace(',', '') != it['gold']: return 'wrong'
    elif TASK == 'sem_nli':
        if letter(t) != it['gold']: return 'wrong'
    elif TASK in ('code_sol', 'code_kod'):
        m = re.findall(r'```python\n(.*?)```', t, re.S)
        if not m: return 'nocode'
        try: tree = ast.parse(m[-1])
        except SyntaxError: return 'syntax'
        if it.get('fn') and not any(isinstance(n, ast.FunctionDef) and n.name == it['fn'] for n in ast.walk(tree)): return 'nofunc'
        if not any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.walk(tree)): return 'nofunc'
    elif TASK in ('en_mcq', 'en_sci_mcq', 'en_logic', 'en_commonsense'):
        if len(re.findall(r'Answer:\s*\**\(?[A-J]\b', t)) < dict(en_mcq=4, en_sci_mcq=3, en_logic=4, en_commonsense=6)[TASK]: return 'format'
    elif TASK == 'en_daily_qa':
        if len(re.findall(r'^\**Q\d*[:.]', t, re.M)) < 6: return 'format'
    elif TASK == 'en_multihop':
        if len(re.findall(r'Answer:', t)) < 5: return 'format'
    return None


def training_text(it, t):
    """The string used for continued pretraining: knowledge rewrites stand alone, the rest keep their question."""
    q = it['prompt']
    if TASK == 'math_worked': return 'Problem: ' + q[len(MATH):].strip() + '\n\nSolution:\n' + t
    if TASK == 'multistep': return 'Problem: ' + q[:-len(MULTI)].strip() + '\n\nSolution:\n' + t
    if TASK in ('code_sol', 'code_kod'): return 'Problem:\n' + q[:-len(CODE)].strip() + '\n\nSolution:\n' + t
    if TASK in ('sem_nli', 'if_follow'): return 'Question: ' + q.strip() + '\n\nAnswer: ' + t
    return t

IT = items()
