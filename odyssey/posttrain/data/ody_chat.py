#!/usr/bin/env python3
"""ody_chat.py: the Odyssey chat layout at token-id level (tokenizer bpe65536_r1).

It is the layout the base model already knows: the format rows mixed into pretraining since step 9000 (build_format_data_v4.py, chat_doc)
and flag_eval/gen_chat.py:
    <|eot|>  [<|system|> enc("\\n" + system)]  <|user|> enc("\\n" + user)  <|assistant|> enc("\\n" + reply)  <|reserved_0|>  <|user|> ...
ids: <|eot|> 0, <|user|> 4, <|assistant|> 5, <|system|> 6, end = <|reserved_0|> 9. No end token after user or system text and no newline
after the end token. The text of a message is encoded together with its leading newline, exactly as in pretraining.
Loss mask: the reply tokens (with their leading newline) and the end token. A prompt for generation ends with <|assistant|>; the model
writes "\\n" + reply and stops with the end token (stop ids 9, 0, 4). <|system|> was never trained in pretraining (see init_system).
Control strings typed inside a message are removed, so they can never act as control tokens.
"""
import json
from tokenizers import Tokenizer

EOT, USER, ASSISTANT, SYSTEM, END = 0, 4, 5, 6, 9
ROLE_ID = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}
STOP_IDS = [END, EOT, USER]
CONTROL_STRINGS = ("<|eot|>", "<|user|>", "<|assistant|>", "<|system|>", "<|reserved_0|>", "<|end|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>")
TOKENIZER = "/opt/fd1t/tok/bpe65536_r1.json"


TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
              "<tools></tools> XML tags:\n<tools>")
TOOLS_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
              "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
def tool_call_text(calls):
    return "\n".join('<tool_call>\n{"name": "' + c["name"] + '", "arguments": ' + json.dumps(c["arguments"], ensure_ascii=False) + '}\n</tool_call>' for c in calls)


def parse_tool_calls(text):
    """(plain text before the first call, [{"name", "arguments"}] or None if a <tool_call> block is not valid JSON with a name and an
    arguments object). Used by the evaluations and by the sandbox loop."""
    import re
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    head = text.split("<tool_call>", 1)[0].strip()
    if not blocks: return head, ([] if "<tool_call>" not in text else None)
    calls = []
    for b in blocks:
        try: o = json.loads(b)
        except Exception: return head, None
        if not isinstance(o, dict) or not isinstance(o.get("name"), str) or not isinstance(o.get("arguments"), dict): return head, None
        calls.append(dict(name=o["name"], arguments=o["arguments"]))
    return head, calls


class OdyRenderer:
    def __init__(self, tokenizer_json=TOKENIZER):
        self.tok = Tokenizer.from_file(tokenizer_json)
        for i, s in ((EOT, "<|eot|>"), (USER, "<|user|>"), (ASSISTANT, "<|assistant|>"), (SYSTEM, "<|system|>"), (END, "<|reserved_0|>")):
            assert self.tok.id_to_token(i) == s, (i, s, self.tok.id_to_token(i))

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    @staticmethod
    def clean(text):
        for s in CONTROL_STRINGS: text = text.replace(s, "")
        return text.strip("\n")

    def render(self, messages):
        """(ids, mask) of a whole conversation; mask is 1 on every reply token and its end token."""
        ids, mask = [EOT], [0]
        for m in messages:
            body = self.enc("\n" + self.clean(m["content"]))
            if m["role"] == "assistant":
                ids += [ASSISTANT] + body + [END]; mask += [0] + [1] * (len(body) + 1)
            else:
                ids += [ROLE_ID[m["role"]]] + body; mask += [0] * (len(body) + 1)
        return ids, mask

    def render_tools(self, messages, tools=None):
        """(ids, mask) of a conversation with function calling, token-identical to compat/chat_template.jinja:
        the function signatures (OpenAI-style dicts) go into the system block inside <tools></tools>; an assistant message may carry
        "tool_calls": [{"name", "arguments": dict}], written as <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call> after its text;
        consecutive "tool" messages become one user turn of <tool_response> blocks. mask is 1 on assistant text, calls and end tokens."""
        ids, mask = [EOT], [0]; msgs = list(messages); sys = ""
        if msgs and msgs[0]["role"] == "system": sys = self.clean(msgs[0]["content"]); msgs = msgs[1:]
        if tools: sys = (sys + "\n\n" if sys else "") + TOOLS_HEAD + "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools) + TOOLS_TAIL
        if sys:
            body = self.enc("\n" + sys); ids += [SYSTEM] + body; mask += [0] * (len(body) + 1)
        k = 0
        while k < len(msgs):
            m = msgs[k]; role = m["role"]
            if role == "assistant":
                text = self.clean(m.get("content") or ""); calls = m.get("tool_calls") or []
                if calls: text += ("\n" if text else "") + tool_call_text(calls)
                body = self.enc("\n" + text); ids += [ASSISTANT] + body + [END]; mask += [0] + [1] * (len(body) + 1); k += 1
            elif role == "tool":
                seg = ""
                while k < len(msgs) and msgs[k]["role"] == "tool":
                    seg += "\n<tool_response>\n" + self.clean(msgs[k]["content"]) + "\n</tool_response>"; k += 1
                body = self.enc(seg); ids += [USER] + body; mask += [0] * (len(body) + 1)
            else:
                body = self.enc("\n" + self.clean(m["content"])); ids += [ROLE_ID[role]] + body; mask += [0] * (len(body) + 1); k += 1
        return ids, mask

    def prompt_tools(self, messages, tools=None):
        """ids of a conversation that ends with a user or tool message, ready for the model to answer or call."""
        assert messages[-1]["role"] != "assistant"
        return self.render_tools(messages, tools)[0] + [ASSISTANT]

    def prompt(self, messages):
        """ids of a conversation that ends with a user (or system) message, ready for the model to write the reply."""
        assert messages[-1]["role"] != "assistant"
        return self.render(messages)[0] + [ASSISTANT]

    def reply_text(self, ids):
        """Decode generated ids up to the first stop id; the leading newline is dropped."""
        out = []
        for t in ids:
            if t in STOP_IDS: break
            out.append(t)
        return self.tok.decode(out, skip_special_tokens=False).lstrip("\n")


def init_system(model, renderer):
    """<|system|> never occurred in pretraining: start its embedding at the mean embedding of the tokens of " system" and "System"."""
    import torch
    ids = sorted(set(renderer.enc(" system") + renderer.enc("System") + renderer.enc(" System")))
    with torch.no_grad():
        w = model.emb.weight; w[SYSTEM] = w[ids].float().mean(0).to(w.dtype)
    return ids
