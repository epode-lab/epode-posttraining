"""Chat rendering at token-id level for Note 0.5B / Verse 1B / Prelude 1B (bpe49152) and Saga 7B (bpe65536_r1).

Same template as the released Instruct models (v12/runs17/chat/chat_format.py):
    <|eot|> then per message  <|role|>\\n{content}<|end|>\\n      (<|end|> = <|reserved_0|>, id 9)
ids: <|eot|> 0, <|user|> 4, <|assistant|> 5, <|system|> 6, <|end|> 9.
Loss mask: assistant content + its end token (the model learns to stop). Headers, other roles and the newline after
<|end|> are context. Control ids are inserted as ids; message text is encoded as plain text, and control strings typed
inside a message are removed, so they can never act as control tokens.
"""
from tokenizers import Tokenizer

EOT, USER, ASSISTANT, SYSTEM, END = 0, 4, 5, 6, 9
ROLE_ID = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}
CONTROL_STRINGS = ("<|eot|>", "<|user|>", "<|assistant|>", "<|system|>", "<|reserved_0|>", "<|end|>", "<|im_start|>",
                   "<|im_end|>", "<|endoftext|>", "<|think|>", "<|/think|>")
JINJA = ("{{ bos_token }}{% for m in messages %}{{ '<|' + m['role'] + '|>\n' + m['content'] + '<|reserved_0|>\n' }}"
         "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}")


JINJA_CANTO = ("{{ '<|endoftext|>' }}{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}"
               "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


class Renderer:
    """kind "verse" (Note / Verse / Saga: role tokens, <|end|> = id 9) or "canto" (cl100k: <|endoftext|> 100257,
    <|im_start|> 100264 + role text, <|im_end|> 100265), detected from the tokenizer. Use .EOT / .END / .stop_ids / .jinja."""
    def __init__(self, tokenizer_json):
        self.tok = Tokenizer.from_file(tokenizer_json)
        if self.tok.token_to_id("<|im_start|>") == 100264:
            assert self.tok.id_to_token(100257) == "<|endoftext|>" and self.tok.id_to_token(100265) == "<|im_end|>"
            self.kind, self.EOT, self.END, self.IM_START, self.jinja = "canto", 100257, 100265, 100264, JINJA_CANTO
        else:
            assert self.tok.id_to_token(EOT) == "<|eot|>" and self.tok.id_to_token(END) == "<|reserved_0|>"
            assert self.tok.id_to_token(USER) == "<|user|>" and self.tok.id_to_token(ASSISTANT) == "<|assistant|>"
            self.kind, self.EOT, self.END, self.jinja = "verse", EOT, END, JINJA
        self.stop_ids = [self.END, self.EOT]
        self.nl = self.enc("\n")

    def header(self, role):
        return ([ROLE_ID[role]] + self.nl) if self.kind == "verse" else ([self.IM_START] + self.enc(role + "\n"))

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids if s else []

    @staticmethod
    def clean(text):
        for s in CONTROL_STRINGS:
            text = text.replace(s, "")
        return text

    def render(self, messages):
        """(ids, mask): mask 1 on every assistant content token and its end token."""
        ids, mask = [self.EOT], [0]
        for m in messages:
            h = self.header(m["role"])
            body = self.enc(self.clean(m["content"]))
            a = 1 if m["role"] == "assistant" else 0
            ids += h + body + [self.END] + self.nl
            mask += [0] * len(h) + [a] * (len(body) + 1) + [0] * len(self.nl)
        return ids, mask

    def prompt(self, messages):
        ids, _ = self.render(messages)
        return ids + self.header("assistant")
