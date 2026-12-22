#!/usr/bin/env python3
"""think_format.py: the "think first, then answer" reply format of Odyssey in one place (standard library only).

Reply in think mode            Reply in direct mode (default)
  <think>                        answer
  reasoning
  </think>
  (empty line)
  answer
The tags are plain text, not new special tokens: in the 12-18 experiments new tokens were never closed reliably, text tags were.

Mode switch: the last line of the LAST user message is exactly "/think". Without that line the model answers directly. Reasons:
  * the switch is part of the message text, so data/ody_chat.py, the Jinja template and every server work unchanged, and training needs no
    special loss mask: the reply's "<think>" is always conditioned on something visible in the prompt, so default behaviour is not touched;
  * <|system|> was never trained in pretraining and system text is far away in long chats, so it is a weak place for a switch;
  * it is decided per turn. with_mode() removes the switch and the think blocks of all finished turns, so a history looks the same whether
    or not earlier turns used thinking (short context, and "no switch on the last turn" always means direct).
Only a line of its own counts: a path such as "ls /think" does not switch the mode. A server can additionally force the block by starting the
reply with PREFILL; pass prefilled=True to split() / validate() when the returned text then lacks the opening tag."""
from __future__ import annotations
import re

OPEN, CLOSE, SWITCH = "<think>", "</think>", "/think"
PREFILL = OPEN + "\n"
MODES = ("think", "direct")

# ---------------------------------------------------------------------------------------------------------------- shared text helpers
NUM = re.compile(r"-?\d[\d,]*\.?\d*")                    # same number pattern as posttrain_v1/code/chat_eval.py
CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)            # same block pattern as engine/pt_eval.py and sampler/pt_sample.py
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_UNIT = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]|\w+|[^\w\s]")


def is_zh(text):
    """True when at least a fifth of the letters are Chinese characters."""
    z = len(_CJK.findall(text)); a = len(re.findall(r"[A-Za-z]", text))
    return z > 0 and z >= 0.2 * (z + a / 4)


def est_tokens(text):
    """Token estimate without the tokenizer: 1.5 Chinese characters or 3.6 other characters per token."""
    z = len(_CJK.findall(text)); return int(round(z / 1.5 + (len(text) - z) / 3.6)) if text else 0


def norm_space(text):
    return re.sub(r"\s+", " ", text).strip()


def shingles(text, n=5):
    """Set of n-grams of words / single Chinese characters / punctuation, case-insensitive."""
    u = _UNIT.findall(text.lower()); return {tuple(u[i:i + n]) for i in range(len(u) - n + 1)}


def loops(text):
    """The project's loop rule (chat_eval.loops): a line of > 10 characters three times, or three repeated 12-grams of words."""
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 10]
    if lines and max(lines.count(l) for l in set(lines)) >= 3: return True
    w = text.split(); g = [" ".join(w[i:i + 12]) for i in range(0, max(0, len(w) - 12))]
    return len(g) - len(set(g)) >= 3


def _braced(s, j):
    """s[j] is the first character after an opening brace -> index of the matching closing brace, or -1."""
    d = 1
    while j < len(s):
        d += {"{": 1, "}": -1}.get(s[j], 0)
        if d == 0: return j
        j += 1
    return -1


def last_boxed(s):
    r"""Content of the last \boxed{...}, or None (also when that last one is not closed)."""
    i = s.rfind("\\boxed{")
    if i < 0: return None
    e = _braced(s, i + 7); return s[i + 7:e] if e >= 0 else None


def unbox(s):
    r"""Replace every closed \boxed{x} by x."""
    i = s.find("\\boxed{")
    while i >= 0:
        e = _braced(s, i + 7)
        if e < 0: i = s.find("\\boxed{", i + 7); continue
        s = s[:i] + s[i + 7:e] + s[e + 1:]; i = s.find("\\boxed{", i)
    return s


def longest_block(text):
    """Longest fenced Python block (the first one on ties), or None. This is the block the verifiers execute."""
    b = CODE_BLOCK.findall(text); return max(b, key=len) if b else None


# ---------------------------------------------------------------------------------------------------------------- mode switch
def has_switch(text):
    return text.rstrip().rpartition("\n")[2].strip() == SWITCH


def strip_switch(text):
    while has_switch(text): text = text.rstrip()[:-len(SWITCH)].rstrip()
    return text


def requested_mode(messages):
    """Mode asked for by a chat: decided by the last user message only."""
    for m in reversed(messages):
        if m["role"] == "user": return "think" if has_switch(m["content"]) else "direct"
    return "direct"


def with_mode(messages, mode):
    """Copy of a chat with the wanted mode for the next (or final) reply. Finished turns lose their switch line and their think blocks;
    replies after the last user message (the one being trained, or steps of a running tool loop) stay as they are."""
    if mode not in MODES: raise ValueError(f"unknown mode {mode!r}")
    last = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    if last < 0: raise ValueError("the chat has no user message")
    out = []
    for i, m in enumerate(messages):
        m = dict(m)
        if m["role"] == "user":
            m["content"] = strip_switch(m["content"])
            if i == last and mode == "think": m["content"] = (m["content"].rstrip() + "\n\n" + SWITCH).lstrip("\n")
        elif m["role"] == "assistant" and i < last and m.get("content"): m["content"] = strip(m["content"])
        out.append(m)
    return out


# ---------------------------------------------------------------------------------------------------------------- writing and reading a reply
def join(thinking, answer):
    """Write a think reply; raises ValueError when the parts cannot make a well-formed one."""
    th, an = thinking.strip(), answer.strip()
    if not th or not an: raise ValueError("thinking and answer must not be empty")
    if any(t in p for t in (OPEN, CLOSE) for p in (th, an)): raise ValueError("think tags inside a part")
    return f"{OPEN}\n{th}\n{CLOSE}\n\n{an}"


def _parse(reply, prefilled=False):
    """-> (thinking, answer, [structural error codes]). Codes: text_before, missing_open, unterminated, nested_tags, multiple_blocks,
    empty_thinking, empty_answer."""
    t = reply
    if prefilled and not t.lstrip().startswith(OPEN): t = PREFILL + t
    n_open, n_close = t.count(OPEN), t.count(CLOSE)
    if not n_open and not n_close: return "", t.strip(), ([] if t.strip() else ["empty_answer"])
    err = []; i, c = t.find(OPEN), t.rfind(CLOSE); depth = deepest = 0
    for m in re.finditer(r"</?think>", t):
        depth = depth + 1 if m.group() == OPEN else max(0, depth - 1); deepest = max(deepest, depth)
    if deepest > 1: err.append("nested_tags")
    elif n_open > 1 or n_close > 1: err.append("multiple_blocks")
    if i < 0 or 0 <= t.find(CLOSE) < i: err.append("missing_open")
    elif t[:i].strip(): err.append("text_before")
    if t.rfind(OPEN) > c:                                    # the last block is still open: the user never gets an answer
        err.append("unterminated"); return t[i + len(OPEN):].strip(), "", err
    th = t[i + len(OPEN) if 0 <= i < c else 0:c].strip(); an = t[c + len(CLOSE):].strip()
    if not th: err.append("empty_thinking")
    if not an: err.append("empty_answer")
    return th, an, err


def split(reply, prefilled=False):
    """-> (thinking, answer, well_formed). The answer is always the text after the LAST </think>; it is "" when a block is still open. A reply
    without tags is a well-formed direct reply: ("", reply, True)."""
    th, an, err = _parse(reply, prefilled); return th, an, not err


def strip(reply, prefilled=False):
    """What the user sees: the answer without the think block."""
    return _parse(reply, prefilled)[1]


def is_copy(thinking, answer):
    """True when the thinking adds nothing to the answer: equal to it, contained in it, or >= 90% of its 5-grams occur in it. The opposite
    direction (a short answer that occurs in the thinking) is normal and not a copy."""
    a, b = norm_space(thinking).lower(), norm_space(answer).lower()
    if not a or not b: return False
    if a in b: return True
    s = shingles(a); return len(s) >= 8 and len(s & shingles(b)) >= 0.9 * len(s)


def validate(reply, mode, prefilled=False):
    """List of error codes, empty when the reply is valid for the mode. Adds to the structural codes: no_block (think mode without a block),
    thinking_copies_answer, unexpected_block (direct mode with a think tag)."""
    if mode not in MODES: raise ValueError(f"unknown mode {mode!r}")
    tagged = OPEN in reply or CLOSE in reply or prefilled
    if mode == "direct": return ["unexpected_block"] if tagged else ([] if reply.strip() else ["empty_answer"])
    if not tagged: return ["no_block"] + ([] if reply.strip() else ["empty_answer"])
    th, an, err = _parse(reply, prefilled)
    return err + (["thinking_copies_answer"] if is_copy(th, an) else [])


# ---------------------------------------------------------------------------------------------------------------- free-form solution -> parts
# Quantifiers are bounded so that long runs of spaces or markers stay linear.
# A closing statement ("So the final answer is ...", "**Answer:** ...", "#### 7", "因此答案是 ...") at the start of a line or sentence.
_CLOSING = re.compile(r"(?:^|(?<=[.!?。！？]))[*# \t]{0,8}(?:(?:so|thus|therefore|hence|finally|in conclusion)\b[,，]?\s*)?(?:the\s+)?"
                      r"(?:(?:final|correct|right|best)\s+)*(?:answer|option|choice)\b\**\s*(?:is\b|[:：]|\n)"
                      r"|^[ \t]*####\s"
                      r"|(?:^|(?<=[。！？.!?]))[*# \t]{0,8}(?:因此|所以|故|综上|综上所述)?[，,]?[ \t]{0,4}(?:正确|最终)?(?:答案|选项)\s*(?:[是为：:]|应[该为])", re.I | re.M)
_LETTER_AT = r"(?:\\boxed\{)?\s*[（(]?([A-J])[)）]?(?![A-Za-z'’])"
_MC_STATE = re.compile(r"(?:answer|correct (?:option|choice))\s*(?:is|:)[^A-Za-z\n]{0,14}" + _LETTER_AT + r"|\\boxed\{\(?([A-J])\)?\}|答案[是为：:\s]*[（(]?([A-J])")
_EXACT = re.compile(r"^[ \t>*#]{0,8}(?:(?:final\s+)?answer|(?:最终)?答案)\s*\**\s*[:：]\s*\**[ \t]*(\S[^\n]*)$", re.I | re.M)


def cut_closing(text, max_tail=240):
    """Remove the closing answer statement at the end of a solution (only when at most max_tail characters follow its start)."""
    t = text.rstrip(); m = None
    for m in _CLOSING.finditer(t): pass
    return t[:m.start()].rstrip() if m and len(t) - m.start() <= max_tail else t


def exact_value(text):
    """Value of the last "Answer: ..." / "答案：..." line, without markdown emphasis; None when there is no such line."""
    v = _EXACT.findall(text)
    if not v: return None
    return v[-1].strip().strip("*").strip() or None


def _need(thinking, min_chars):
    return thinking if len(norm_space(thinking)) >= min_chars else None


def convert_math(solution, zh=False, min_chars=20):
    r"""Verified maths solution -> (thinking or None, "The answer is $\boxed{v}$.") or None without a final value. v = last boxed value, else the
    last number (the rule of the verifier). Boxes inside the thinking are opened, so the only box is the final one. The closing statement is
    dropped when the value is still derived in what remains."""
    v = last_boxed(solution)
    if v is None:
        n = NUM.findall(solution.replace("$", "")); v = n[-1].replace(",", "").rstrip(".") if n else None
    if not v or not v.strip(): return None
    v = v.strip(); squeeze = lambda s: re.sub(r"[\s,]", "", s)
    full = unbox(solution).strip(); cut = unbox(cut_closing(solution)).strip()
    if squeeze(v) not in squeeze(cut): cut = full
    return _need(cut, min_chars), (f"答案是 $\\boxed{{{v}}}$。" if zh else f"The answer is $\\boxed{{{v}}}$.")


def convert_code(solution, min_chars=20):
    """Verified code reply -> (thinking or None, fenced code) or None without a code block. The code is the block the verifier executed (the
    longest). The thinking is the prose BEFORE it without other code blocks: code drafted inside the thinking made the model stop there
    (HumanEval 47 -> 11 in the 12-18 runs), and prose after the code explains a result instead of leading to it."""
    code = longest_block(solution)
    if code is None or not code.strip(): return None
    m = next(m for m in CODE_BLOCK.finditer(solution) if m.group(1) == code)
    pre = re.sub(r"\n{3,}", "\n\n", re.sub(r"```.*?```", "", solution[:m.start()], flags=re.S)).strip()
    pre = re.sub(r"(?:\A|\n)[^\n]{0,80}\b(?:code|implementation|function|solution|program)\b[^\n]{0,40}[:：]\Z", "", pre, flags=re.I)     # "Here is the code:"
    return _need(pre.strip(), min_chars), "```python\n" + code.strip("\n") + "\n```"


def convert_choice(solution, zh=False, letter_only=False, min_chars=20):
    """Verified multiple-choice reply -> (thinking or None, "The answer is (X).") or None without an explicit final statement. Only text before the
    last statement counts as thinking: an answer-first reply justifies afterwards and yields None as thinking."""
    m = None
    for m in _MC_STATE.finditer(solution): pass
    if m is None:
        s = solution.strip().strip("*().（）。 "); return (None, _choice(s, zh, letter_only)) if re.fullmatch(r"[A-J]", s) else None
    x = next(g for g in m.groups() if g); head = solution[:m.end()]; th = cut_closing(head)
    if th == head.rstrip(): th = head[:max(head.rfind("\n", 0, m.start()), *(head.rfind(p, 0, m.start()) for p in (". ", "。", "! ", "? ")), -1) + 1]
    return _need(unbox(th).strip(), min_chars), _choice(x, zh, letter_only)


def _choice(x, zh, letter_only):
    return x if letter_only else (f"答案是 ({x})。" if zh else f"The answer is ({x}).")


def convert_exact(solution, zh=False, min_chars=20):
    """Verified reply that ends with "Answer: v" / "答案：v" -> (thinking or None, that line) or None without such a line."""
    v = exact_value(solution)
    if v is None: return None
    m = None
    for m in _EXACT.finditer(solution): pass
    return _need(solution[:m.start()].strip(), min_chars), (f"答案：{v}" if zh else f"Answer: {v}")
