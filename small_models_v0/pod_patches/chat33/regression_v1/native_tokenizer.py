"""HFLM-compatible tokenizer using the verified training codec, not old HF IDs.

Imports are lazy. It never downloads or creates a tokenizer. Chat rendering is
performed at token-ID level; text typed by a benchmark user stays plain text.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

NATIVE_49152_SHA = "7d5bb75d1020b8cdcb9593dcb18c781e1df1ae82960dc4f16aaeda1368a249a4"
SAGA_65536_SHA = "053e1cfe0807f7fdf3d6327111d32f775b57778b445c5fd91acef06c604f3b9a"
CL100K_RANKS_SHA = "3494aad2103f500f737237788f1e4c5237da95faba58dec1c2327e5b20024443"


def build_tokenizer(kind, tokenizer_path=None):
    from transformers import PreTrainedTokenizer, BatchEncoding
    if kind not in ("note05b", "verse1b", "canto3b", "saga7b"):
        raise ValueError("Unknown native tokenizer kind")
    canto = kind == "canto3b"
    if canto:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        h = hashlib.sha256()
        for token, rank in sorted(enc._mergeable_ranks.items(), key=lambda x: x[1]):
            h.update(rank.to_bytes(4, "little")); h.update(len(token).to_bytes(4, "little")); h.update(token)
        if h.hexdigest() != CL100K_RANKS_SHA:
            raise ValueError("cl100k rank mapping differs from native training")
        ordinary = enc.encode_ordinary
        vocab, eot, end = 100352, 100257, 100265
        controls = {"<|endoftext|>": eot, "<|im_start|>": 100264, "<|im_end|>": end}
        roles = {r: [100264] + ordinary(r + "\n") for r in ("system", "user", "assistant")}
        def decode_plain(ids):
            return enc.decode(ids)
        ordinary_id = lambda i: 0 <= i < 100256
        identity = {"family": "cl100k_base", "ranks_sha256": CL100K_RANKS_SHA}
    else:
        from tokenizers import Tokenizer
        path = Path(tokenizer_path)
        saga = kind == "saga7b"
        if hashlib.sha256(path.read_bytes()).hexdigest() != (SAGA_65536_SHA if saga else NATIVE_49152_SHA):
            raise ValueError("native tokenizer mapping differs from native training")
        payload = json.loads(path.read_text())
        payload["added_tokens"] = []
        codec = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))
        vocab, eot, end = (65536 if saga else 49152), 0, 9
        controls = {"<|eot|>": eot, "<|user|>": 4, "<|assistant|>": 5,
                    "<|system|>": 6, "<|reserved_0|>": end}
        def ordinary(text):
            ids = codec.encode(text, add_special_tokens=False).ids if text else []
            if any(i < 32 or i >= vocab for i in ids):
                raise ValueError("Plain user content became a control ID")
            return ids
        roles = {r: [i] + ordinary("\n") for r, i in {"system": 6, "user": 4, "assistant": 5}.items()}
        decode_plain = lambda ids: codec.decode(ids, skip_special_tokens=False)
        ordinary_id = lambda i: 32 <= i < vocab
        identity = {"family": "bpe65536_r1", "sha256": SAGA_65536_SHA} if saga else {"family": "bpe49152", "sha256": NATIVE_49152_SHA}
    reverse_controls = {value: key for key, value in controls.items()}
    bos_name = "<|endoftext|>" if canto else "<|eot|>"
    end_name = "<|im_end|>" if canto else "<|reserved_0|>"

    class NativeTokenizer(PreTrainedTokenizer):
        def __init__(self):
            self._vocab = {f"__native_id_{i}__": i for i in range(vocab)}
            for name, idx in controls.items():
                del self._vocab[f"__native_id_{idx}__"]
                self._vocab[name] = idx
            self._tokens = {v: k for k, v in self._vocab.items()}
            self._rendered = {}
            self.native_identity = dict(identity, plain_content_no_control_tokens=True)
            self.native_kind = kind
            super().__init__(bos_token=bos_name, eos_token=end_name, pad_token=bos_name,
                             model_max_length=4096, clean_up_tokenization_spaces=False,
                             name_or_path="epode_native_" + kind, padding_side="left")
            # A display-only marker: apply_chat_template below owns actual IDs.
            self.chat_template = "epode_native_token_ids_v1"
            if (self.bos_token_id, self.eos_token_id, self.pad_token_id) != (eot, end, eot):
                raise AssertionError("Transformers remapped native control IDs")

        @property
        def vocab_size(self):
            return vocab

        def get_vocab(self):
            return dict(self._vocab)

        def _convert_token_to_id(self, token):
            if token not in self._vocab:
                raise ValueError("Unknown native token symbol")
            return self._vocab[token]

        def _convert_id_to_token(self, index):
            return self._tokens[index]

        def _tokenize(self, text):
            return [self._tokens[i] for i in ordinary(text)]

        def encode(self, text, text_pair=None, add_special_tokens=True, **kwargs):
            if text_pair is not None or not isinstance(text, str):
                raise ValueError("Native benchmark tokenizer accepts one text string")
            if text in self._rendered:
                # Already contains exactly one native BOS and explicit headers.
                return list(self._rendered[text])
            ids = ordinary(text)
            return ([eot] + ids) if add_special_tokens else ids

        def __call__(self, text, text_pair=None, add_special_tokens=True, padding=False,
                     truncation=False, max_length=None, return_tensors=None, **kwargs):
            if text_pair is not None:
                raise ValueError("Text pairs are not used in this pinned HFLM integration")
            single = isinstance(text, str)
            texts = [text] if single else list(text)
            sequences = [self.encode(s, add_special_tokens=add_special_tokens) for s in texts]
            if truncation and max_length is not None:
                sequences = [ids[-max_length:] for ids in sequences]
            width = (max_length if padding == "max_length" else max(map(len, sequences), default=0)) if padding else None
            ids, masks = [], []
            for row in sequences:
                n = 0 if width is None else max(0, width - len(row))
                if self.padding_side == "left":
                    ids.append([eot] * n + row); masks.append([0] * n + [1] * len(row))
                else:
                    ids.append(row + [eot] * n); masks.append([1] * len(row) + [0] * n)
            if return_tensors is not None:
                if return_tensors != "pt":
                    raise ValueError("Only PyTorch tensor output is supported")
                import torch
                ids, masks = torch.tensor(ids, dtype=torch.long), torch.tensor(masks, dtype=torch.long)
            elif single:
                ids, masks = ids[0], masks[0]
            return BatchEncoding({"input_ids": ids, "attention_mask": masks})

        def decode(self, token_ids, skip_special_tokens=False, **kwargs):
            if isinstance(token_ids, int):
                token_ids = [token_ids]
            if hasattr(token_ids, "tolist"):
                token_ids = token_ids.tolist()
            out, body = [], []
            def flush():
                if body:
                    out.append(decode_plain(body)); body.clear()
            for raw in token_ids:
                idx = int(raw)
                if ordinary_id(idx):
                    body.append(idx)
                else:
                    flush()
                    if idx in reverse_controls:
                        if not skip_special_tokens:
                            out.append(reverse_controls[idx])
                    else:
                        out.append(f"<|native_unused_{idx}|>")
            flush()
            return "".join(out)

        def batch_decode(self, sequences, **kwargs):
            return [self.decode(x, **kwargs) for x in sequences]

        def apply_chat_template(self, conversation, *, tokenize=True, add_generation_prompt=False,
                                continue_final_message=False, **kwargs):
            if continue_final_message:
                raise ValueError("Continuation inside an existing assistant message is not this protocol")
            if not isinstance(conversation, list) or not conversation:
                raise ValueError("Nonempty text conversation required")
            ids = [eot]
            for m in conversation:
                if m.get("role") not in roles or not isinstance(m.get("content"), str):
                    raise ValueError("Unsupported benchmark message")
                ids += roles[m["role"]] + ordinary(m["content"]) + [end] + ordinary("\n")
            if add_generation_prompt:
                ids += roles["assistant"]
            if tokenize:
                return ids
            # The full messages remain readable in logged requests. The registry
            # prevents arbitrary raw benchmark text from becoming privileged IDs.
            text = "EPODE_NATIVE_CHAT_V1:" + json.dumps({"messages": conversation,
                    "add_generation_prompt": bool(add_generation_prompt)}, sort_keys=True, ensure_ascii=False)
            previous = self._rendered.setdefault(text, ids)
            if previous != ids:
                raise AssertionError("Native template identity collision")
            return text

    return NativeTokenizer()
