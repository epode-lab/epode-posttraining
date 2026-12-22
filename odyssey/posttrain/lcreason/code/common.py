#!/usr/bin/env python3
"""common.py: shared pieces of the long-context code task generators: token counting, disjoint seed ranges, context layout, output rows.

Needs only the standard library. If ODY_TOK names a `tokenizers` JSON file and the package is importable, tokens are counted with it."""
import json
import os
import re

CHARS_PER_TOKEN = 3.6
SPLITS = {"train": (0, 1_000_000_000), "dev": (1_000_000_000, 1_100_000_000), "test": (1_100_000_000, 1_200_000_000)}
CONTROL = re.compile(r"<\|[a-z_0-9]+\|>")          # the chat renderer deletes control strings, so no context may contain one


def estimate_tokens(text):
    return int(round(len(text) / CHARS_PER_TOKEN))


def make_counter():
    """-> count_tokens(text) -> int; the real tokenizer when available, else characters / 3.6."""
    path = os.environ.get("ODY_TOK")
    if path and os.path.isfile(path):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            return estimate_tokens
        tok = Tokenizer.from_file(path)
        return lambda text: len(tok.encode(text, add_special_tokens=False).ids)
    return estimate_tokens


def instance_seed(split, seed, i):
    """Global seed of instance i of a run; raises when it would leave the range of the split (ranges never overlap)."""
    lo, hi = SPLITS[split]
    s = lo + seed + i
    if not lo <= s < hi: raise ValueError(f"seed {seed} + {i} is outside the range of split {split} (size {hi - lo})")
    return s


# ---------------------------------------------------------------- context layout
def _fence(text):
    return "````" if "```" in text else "```"


STYLES = {
    "banner": lambda p, t: f"# === {p} ===\n{t}\n\n",
    "xml": lambda p, t: f'<file path="{p}">\n{t}\n</file>\n\n',
    "fence": lambda p, t: f"### File: {p}\n{_fence(t)}{'python' if p.endswith('.py') else ''}\n{t}\n{_fence(t)}\n\n",
    "ruler": lambda p, t: f"# {'-' * 60}\n# {p}\n# {'-' * 60}\n{t}\n\n",
}
_HEAD_LEN = {"banner": 1, "xml": 1, "fence": 2, "ruler": 3}      # header lines before the file text


def render_files(files, style):
    """files: [(path, text)] -> (context text, {path: start offset of the file text inside the context})."""
    out, start, pos = [], {}, 0
    for path, text in files:
        text = text.strip("\n"); s = STYLES[style](path, text)
        off = 0
        for _ in range(_HEAD_LEN[style]): off = s.index("\n", off) + 1
        start[path] = pos + off; out.append(s); pos += len(s)
    return "".join(out).rstrip("\n"), start


HEADER_RE = {
    "banner": r"^# === (?P<path>\S+) ===$",
    "xml": r'^<file path="(?P<path>[^"]+)">$',
    "fence": r"^### File: (?P<path>\S+)$",
    "ruler": r"^# -{60}\n# (?P<path>\S+)\n# -{60}$",
}


def split_dump(text, header_regex, clean=True):
    """Split a concatenated repository dump into [{"path", "text"}]. header_regex is matched with re.MULTILINE and must have a group named
    `path` (or one unnamed group). Text before the first header is dropped. clean removes the closing </file> / code fence of our own styles."""
    ms = list(re.finditer(header_regex, text, re.M)); out = []
    for k, m in enumerate(ms):
        path = m.groupdict().get("path") or m.group(1)
        body = text[m.end():ms[k + 1].start() if k + 1 < len(ms) else len(text)].strip("\n")
        if clean:
            body = re.sub(r"\n</file>\s*\Z", "", body)
            f = re.match(r"(`{3,})\w*\n(.*)\n\1\s*\Z", body, re.S)
            if f: body = f.group(2)
        out.append(dict(path=path.strip(), text=body.strip("\n")))
    return out


# ---------------------------------------------------------------- prompts and rows
INTRO = {
    "en": ["Below is the source code of a Python project, file by file.", "Here are the files of a Python code base.",
           "Read the following Python project carefully; the question about it depends on several files.",
           "The following listing contains every file of a small Python system."],
    "zh": ["下面是一个 Python 项目的全部源代码，按文件依次给出。", "以下是一个 Python 代码库中的各个文件。",
           "请仔细阅读下面的 Python 项目，问题的答案取决于多个文件。", "下面列出了一个 Python 系统的所有源文件。"],
}
FORMAT = {"en": "Give the final answer on one line that starts with `Answer:`. ", "zh": "最终答案单独写一行，以“答案：”开头。"}
MARK = {"en": "Answer: ", "zh": "答案："}


def build_prompt(rng, lang, context, question, answer_hint, question_pos="end"):
    """-> (prompt, offset of the context inside it). question_pos: end | start (question before the code, reminder after it)."""
    intro = rng.choice(INTRO[lang]); ask = {"en": "Question: ", "zh": "问题："}[lang] + question
    tail = FORMAT[lang] + answer_hint
    if question_pos == "start": head = f"{intro}\n\n{ask}\n\n"
    else: head = f"{intro}\n\n"
    end = f"\n\n{ask}\n{tail}" if question_pos == "end" else "\n\n" + {"en": "Now answer the question stated before the code. ", "zh": "现在请回答代码前面给出的问题。"}[lang] + tail
    return (head + context + end).strip("\n"), len(head)


def assistant_text(lang, gold, steps, mode):
    """mode: none (answer only) | after (answer, then derivation) | before (derivation, then answer)."""
    ans = MARK[lang] + gold
    if mode == "none" or not steps: return ans
    body = "\n".join("- " + s for s in steps)
    if mode == "after": return ans + "\n\n" + {"en": "Derivation:\n", "zh": "推导：\n"}[lang] + body
    return {"en": "Derivation:\n", "zh": "推导：\n"}[lang] + body + "\n\n" + ans


def to_chat_row(inst, mode):
    a = assistant_text(inst["lang"], inst["gold"], inst["steps"], mode)
    return dict(id=inst["id"], task=inst["task"], lang=inst["lang"],
                messages=[dict(role="user", content=inst["prompt"]), dict(role="assistant", content=a)], meta=dict(inst["meta"], gold=inst["gold"]))


def to_pool_row(inst):
    """`task` is needed by verify.check; it is repeated in meta so that a reader that keeps only the documented keys still has it."""
    return dict(id=inst["id"], kind="exact", prompt=inst["prompt"], gold=inst["gold"], meta=dict(inst["meta"], task=inst["task"], lang=inst["lang"]))


class Writer:
    """Streams instances to the chat file and / or the pool file."""
    def __init__(self, chat=None, pool=None, derivation="after"):
        self.mode = derivation; self.fc = self._open(chat); self.fp = self._open(pool)

    @staticmethod
    def _open(path):
        if not path: return None
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        return open(path, "w", encoding="utf-8")

    def add(self, inst):
        if self.fc: self.fc.write(json.dumps(to_chat_row(inst, self.mode), ensure_ascii=False) + "\n")
        if self.fp: self.fp.write(json.dumps(to_pool_row(inst), ensure_ascii=False) + "\n")

    def close(self):
        for f in (self.fc, self.fp):
            if f: f.close()


def add_output_args(ap):
    ap.add_argument("--out_chat", help="chat training rows (jsonl)")
    ap.add_argument("--out_pool", help="evaluation / RL pool rows (jsonl)")
    ap.add_argument("--derivation", choices=["none", "after", "before"], default="after", help="derivation in the chat answer: none, after the answer line, or before it")
    ap.add_argument("--split", choices=list(SPLITS), default="train"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--langs", default="en,zh"); ap.add_argument("--question_pos", choices=["end", "start", "mix"], default="end")
