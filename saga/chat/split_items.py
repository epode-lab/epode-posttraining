"""Chat SFT rows from the multi-item distillation documents (2026-11-27. The K / N2
phases (knowledge Q&A, science MCQ, logic, commonsense) were used only as CPT text; each document holds 4-8 verified-format
items. Every self-contained item becomes one single-turn chat row: user = the question (+ options / premises), assistant = the
teacher's worked answer ending in its answer line. Items that need the source document are dropped (they mention the
document / passage / author / "mentioned" / "according to" ...), as are items without options (MCQ tasks) or without an answer.
  en_qa, en_daily_qa   'Q: ... / A: ...' pairs                       en_sci_mcq   '**Question N**' blocks
  en_logic             '**Item N ...**' blocks (premises inside)       en_commonsense  '**N. ...' numbered items
usage: split_items.py OUT.jsonl VER.jsonl [...]     prints SPLIT_ITEMS {task: rows, dropped reasons}"""
import json, re, sys
from collections import Counter
OUT, files = sys.argv[1], sys.argv[2:]
CTX = re.compile(r'\b(the|this|that) (document|passage|text|article|excerpt|author|writer|story|post|page|deal|offer|source|essay|report|guide|blog|review|announcement|listing|website|video|episode|study above)\b|'
                 r'\bmentioned\b|\baccording to (the|this)\b|\bdescribed (above|in the)\b|\bthe (above|following) (text|passage)\b|\bin the (text|passage|document)\b', re.I)
OPT = re.compile(r'^\s*\(?[A-J][\).:]\s+\S', re.M)
ANS = re.compile(r'(\*\*)?Answer(\*\*)?\s*[:：]\s*\**\s*\(?([A-J])\b', re.I)
SPLIT = re.compile(r'^\s*(\*\*)?\s*(Derivation|Solution|Reasoning|Explanation|Step-by-step|Answer)\b', re.I | re.M)
st = Counter(); rows = []


def blocks(t, pat):
    idx = [m.start() for m in re.finditer(pat, t, re.M)]
    return [t[a:b].strip().strip('-').strip() for a, b in zip(idx, idx[1:] + [len(t)])]


def add(task, q, a, src_id, k):
    q, a = q.strip(), a.strip()
    if len(q) < 30 or len(a) < 20: st[task + ':short'] += 1; return
    if CTX.search(q): st[task + ':needs_doc'] += 1; return
    rows.append(dict(id=f'{src_id}-it{k}', src=f'distill_items_{task}', lang='en',
                     messages=[dict(role='user', content=q), dict(role='assistant', content=a)])); st[task] += 1


for f in files:
    for l in open(f):
        r = json.loads(l); t, txt = r['task'], r['response']
        if t in ('en_qa', 'en_daily_qa'):
            for k, m in enumerate(re.finditer(r'^Q:\s*(.+?)\n+A:\s*(.+?)(?=\n+Q:|\Z)', txt, re.S | re.M)):
                add(t, m.group(1), m.group(2), r['id'], k)
        elif t in ('en_sci_mcq', 'en_logic', 'en_commonsense'):
            pat = {'en_sci_mcq': r'^\s*\**\s*Question\s+\d+', 'en_logic': r'^\s*\**\s*Item\s+\d+', 'en_commonsense': r'^\s*\*\*\d+\.'}[t]
            for k, b in enumerate(blocks(txt, pat)):
                b = re.sub(r'\n-{3,}\s*$', '', b).strip()
                if not OPT.search(b): st[t + ':no_options'] += 1; continue
                if not ANS.search(b): st[t + ':no_answer'] += 1; continue
                head, body = b.split('\n', 1) if '\n' in b else (b, '')
                m = SPLIT.search(body)
                if not m: st[t + ':no_split'] += 1; continue
                q = body[:m.start()]
                if t == 'en_commonsense':   # the item's bold title line carries the scenario
                    q = re.sub(r'^\*\*\d+\.\s*', '', head).strip('* ') + '\n' + q
                add(t, q, body[m.start():], r['id'], k)
with open(OUT, 'w') as fo:
    for x in rows: fo.write(json.dumps(x, ensure_ascii=False) + '\n')
print('SPLIT_ITEMS', json.dumps(st))
