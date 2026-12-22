"""Saga Chat v2 conversation builder (2026-11-28). Two modes:
  scripts META_OUT.jsonl OUT.jsonl : parse the teacher's {"users": [...]} replies into user scripts; drop malformed ones, wrong
        language, and anything sharing a 13-gram (characters for zh, words for en) with the chat eval suites
        (/opt/chat17/evalsets/*.jsonl: MT-Bench, empathy, Chinese chat, rewrite); writes turn-1 rows for gen_chat.py
  next GEN_OUT.jsonl NEXT_IN.jsonl FINAL.jsonl : after a teacher pass, rows with user turns left get the next user turn appended
        (-> NEXT_IN), finished rows go to FINAL (the last assistant message is the teacher's reply to the last user turn)"""
import glob, json, re, sys
mode = sys.argv[1]
CJK = re.compile(r'[一-鿿]')


def grams(t, zh):
    t = re.sub(r'\s+', '' if zh else ' ', t.lower()).strip()
    toks = list(t) if zh else t.split()
    return {' '.join(toks[i:i + 13]) for i in range(max(0, len(toks) - 12))}


if mode == 'scripts':
    META, OUT = sys.argv[2:4]
    ev = set()
    for f in glob.glob('/opt/chat17/evalsets/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            for u in r.get('users') or [m['content'] for m in r['messages'] if m['role'] == 'user']:
                zh = bool(CJK.search(u)); ev |= grams(u, zh)
    st = dict(meta=0, bad_json=0, bad_turns=0, wrong_lang=0, decon=0, kept=0)
    with open(OUT, 'w') as fo:
        for l in open(META):
            r = json.loads(l); st['meta'] += 1; t = r['messages'][-1]['content']
            m = re.search(r'\{.*\}', t, re.S)
            try: users = [u.strip() for u in json.loads(m.group(0))['users'] if isinstance(u, str) and u.strip()]
            except Exception: st['bad_json'] += 1; continue
            if not users or len(users) > 4 or any(len(u) < 4 or len(u) > 2000 for u in users): st['bad_turns'] += 1; continue
            zh = r['lang'] == 'zh'
            if zh != all(CJK.search(u) for u in users[:1]): st['wrong_lang'] += 1; continue
            if any(grams(u, zh) & ev for u in users): st['decon'] += 1; continue
            fo.write(json.dumps(dict(id=r['id'].replace('c5m-', 'c5-'), kind='chat5', lang=r['lang'], lang_ok=True, users=users, turn=1,
                                     messages=[dict(role='user', content=users[0])]), ensure_ascii=False) + '\n'); st['kept'] += 1
    print('CHAT5_SCRIPTS', json.dumps(st), flush=True)
else:
    GEN, NXT, FIN = sys.argv[2:5]; n = f = 0
    with open(NXT, 'w') as fn, open(FIN, 'a') as ff:
        for l in open(GEN):
            r = json.loads(l)
            if r['turn'] < len(r['users']):
                r['messages'] = r['messages'] + [dict(role='user', content=r['users'][r['turn']])]; r['turn'] += 1
                fn.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            else: ff.write(json.dumps(r, ensure_ascii=False) + '\n'); f += 1
    print('CHAT5_NEXT', json.dumps(dict(next=n, final=f)), flush=True)
