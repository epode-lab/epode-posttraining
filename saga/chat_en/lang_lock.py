"""lang_lock.py (2026-12-10): decode-time language lock for the English chat model. Preference training kept raising the share of English
answers that slip into Chinese (p1c-half: 4.1% of IFEval answers, base 0.4%), and data fixes did not remove it (p2c 3.0%). For prompts that
contain no CJK text, the tokens below are suppressed during generation, so a reply cannot switch to Chinese:
  every vocabulary token whose bytes contain a UTF-8 lead byte 0xE3..0xE9 (U+3000..U+9FFF: CJK punctuation, kana, CJK ideographs) or the
  sequences EF BC / EF BD (full-width forms). Byte-level BPE: token strings are mapped back to bytes with the GPT-2 byte table."""
import json, re


def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def cjk_token_ids(tokenizer_json):
    dec = _byte_decoder(); out = []
    for t, i in json.load(open(tokenizer_json))["model"]["vocab"].items():
        try: b = bytes(dec[c] for c in t)
        except KeyError: continue   # special tokens
        if any(0xE3 <= x <= 0xE9 for x in b) or b"\xef\xbc" in b or b"\xef\xbd" in b: out.append(i)
    return sorted(out)


CJK = re.compile(r"[　-鿿＀-￯]")
ASKS_CJK = re.compile(r"(?i)\b(chinese|mandarin|cantonese|japanese|kanji|hanzi|pinyin)\b")
needs_lock = lambda text: not CJK.search(text) and not ASKS_CJK.search(text)   # no lock when the user writes or asks for Chinese / Japanese
