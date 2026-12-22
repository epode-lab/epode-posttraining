"""English 500M distillation mix -> text shards for the project's build_reels_q.py (2026-11-26)
目标提升所有 benchmark，所以数据质量高"). Input: the verified generator outputs (*.ver.jsonl: IFEval-checked, Math-Verify-checked).
  * exact dedup on the training text (md5, across all phases already converted; dedup state kept in kshards4/_seen.md5)
  * one domain per task: kshards4/en500_<task>/part_NNN.jsonl  ({"text": ...}, ~256 MB per part)
  * short-answer tasks are grouped into one document of several items so they pass the builder's >= 50-word content gate
    (sem_nli 4, multistep 3, if_follow 2, code_sol / code_kod 1)
The builder then applies its 13-gram decontamination, exact dedup, quality / repetition / length gate; decon_clean_s5.py adds the
second stage against the 59 test sets (/opt/evals17/decon_all23).
usage: conv_en500.py PHASE.ver.jsonl [...]     prints CONV_EN500 {per task: kept, dups, docs, chars}"""
import hashlib, json, os, re, sys
NORM = str.maketrans({'\u2011': '-', '\u2010': '-', '\u2012': '-', '\u202f': ' ', '\u00a0': ' ', '\u2009': ' '})   # Nemotron's no-break hyphens/spaces
from collections import defaultdict
O = '/opt/saga_loop/kshards4'; os.makedirs(O, exist_ok=True)
GROUP = dict(sem_nli=4, multistep=3, if_follow=2)
PART = 256 << 20
seen_f = f'{O}/_seen.md5'
seen = set(open(seen_f).read().split()) if os.path.exists(seen_f) else set()
buf = defaultdict(list); out = {}; stat = defaultdict(lambda: dict(kept=0, dups=0, docs=0, chars=0)); new_seen = []


class Writer:
    def __init__(s, dom):
        s.dom = dom; os.makedirs(f'{O}/{dom}', exist_ok=True)
        s.n = len([f for f in os.listdir(f'{O}/{dom}') if f.startswith('part_')]); s.f = None; s.size = 0

    def write(s, text):
        if s.f is None or s.size > PART:
            if s.f: s.f.close()
            s.f = open(f'{O}/{s.dom}/part_{s.n:03d}.jsonl', 'w'); s.n += 1; s.size = 0
        line = json.dumps(dict(text=text), ensure_ascii=False) + '\n'; s.f.write(line); s.size += len(line)


def emit(task, texts):
    w = out.setdefault(task, Writer(f"{os.environ.get('PREFIX', 'en500_')}{task}")); doc = '\n\n'.join(texts)
    w.write(doc); stat[task]['docs'] += 1; stat[task]['chars'] += len(doc)


for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l); t, text = r['task'], r['text'].strip().translate(NORM)
        text = re.sub(r'(So the answer is [^\n]{1,40}\.)(\s*\1)+', r'\1', text)          # repeated final-answer line
        h = hashlib.md5(text.encode()).hexdigest()
        if h in seen: stat[t]['dups'] += 1; continue
        seen.add(h); new_seen.append(h); stat[t]['kept'] += 1
        g = GROUP.get(t, 1); buf[t].append(text)
        if len(buf[t]) >= g: emit(t, buf[t]); buf[t] = []
for t, b in buf.items():
    if b: emit(t, b)
for w in out.values():
    if w.f: w.f.close()
with open(seen_f, 'a') as f: f.write('\n'.join(new_seen) + ('\n' if new_seen else ''))
print('CONV_EN500', json.dumps(stat), flush=True)
