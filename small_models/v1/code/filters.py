"""Quality filters for normalized SFT rows (spec section 4.1, with the Epode deviations noted in README_zh.md).

check(row, ntok, lim) -> None if kept, else a short reject reason. ntok(text) counts tokens with the model's tokenizer.
"""
import re, unicodedata

IDENTITY = re.compile(
    r"\b(I am|I'm|as)\s+(an?\s+)?(ChatGPT|GPT-?[345]\w*|OpenAI|Claude|Anthropic|Qwen|Tongyi|Llama|LLaMA|Gemini|Bard|"
    r"Mistral|DeepSeek|Nemotron|Phi-?\d|SmolLM)\b|\b(trained|developed|created|built) by (OpenAI|Anthropic|Google|Meta|"
    r"Alibaba|Mistral|DeepSeek|NVIDIA|Microsoft|Hugging ?Face)\b|我是(ChatGPT|通义|千问|文心|Claude|Kimi|豆包|DeepSeek)|由(OpenAI|阿里|百度|字节|月之暗面)(开发|训练)",
    re.I)
PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}|\[(INSERT|YOUR|PLACEHOLDER|NAME)[^\]]*\]|<PLACEHOLDER>|lorem ipsum", re.I)
BOILER = re.compile(r"(click here to|subscribe to our|cookie policy|all rights reserved|扫码关注|关注公众号|点击阅读原文)", re.I)
REFUSAL_OK = True   # refusals / uncertainty statements are never rejected for being short


def ngram_rep_frac(text, n=4):
    w = text.split()
    if len(w) < 2 * n:
        return 0.0
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    seen, rep = set(), 0
    for g in grams:
        if g in seen:
            rep += 1
        seen.add(g)
    return rep / len(grams)


def line_rep_frac(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 4:
        return 0.0
    return 1 - len(set(lines)) / len(lines)


def is_prose(text):
    return "```" not in text and text.count("\\") < 10 and text.count("$") < 6


def order_ok(msgs):
    roles = [m["role"] for m in msgs]
    if roles and roles[0] == "system":
        roles = roles[1:]
    if len(roles) < 2 or roles[-1] != "assistant":
        return False
    return all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles))


def check(row, ntok, lim):
    msgs = row["messages"]
    if not order_ok(msgs):
        return "order"
    total = 0
    for m in msgs:
        c = m["content"]
        if not isinstance(c, str) or not c.strip():
            return "empty"
        if "\ufffd" in c or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", c):
            return "unicode"
        n = ntok(c); total += n
        if m["role"] == "user":
            if n < lim["min_user"] or n > lim["max_user"]:
                return "user_len"
        elif m["role"] == "assistant":
            short_ok = row.get("domain") in ("constraints", "rewrite", "structured", "safety") or n >= lim["min_asst"]
            if not short_ok or n > lim["max_asst"]:
                return "asst_len"
            if c.count("```") % 2:
                return "open_fence"
            if IDENTITY.search(c):
                return "identity"
            if is_prose(c) and ngram_rep_frac(c) > lim["max_rep4"]:
                return "rep4"
            if line_rep_frac(c) > lim["max_line_rep"]:
                return "line_rep"
        if PLACEHOLDER.search(c):
            return "placeholder"
        if BOILER.search(c):
            return "boilerplate"
    if total + 4 * len(msgs) + 1 > lim["max_total"]:
        return "total_len"
    return None
