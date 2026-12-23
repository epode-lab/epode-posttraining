"""CPU test of the chat renderer used by every post-training pipeline: token layout, loss mask, end token and removal of control
strings typed inside a message. Builds a tiny byte-level BPE tokenizer with the Epode control tokens at the real ids (no download)."""
import os
import sys

import pytest

tokenizers = pytest.importorskip("tokenizers")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "small_models", "v1", "code"))
import chat_render as C  # noqa: E402

CONTROL = ["<|eot|>", "<|pad|>", "<|x2|>", "<|x3|>", "<|user|>", "<|assistant|>", "<|system|>", "<|x7|>", "<|x8|>", "<|reserved_0|>"]


@pytest.fixture(scope="module")
def tok_file(tmp_path_factory):
    # A byte-level BPE with no merges: the control tokens at their real ids, then the 256 byte symbols (no training step, so it works
    # with every tokenizers version).
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    vocab = {t: i for i, t in enumerate(CONTROL)}
    for ch in pre_tokenizers.ByteLevel.alphabet():
        vocab.setdefault(ch, len(vocab))
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    t.add_special_tokens(CONTROL)
    p = tmp_path_factory.mktemp("tok") / "tokenizer.json"; t.save(str(p)); return str(p)


def test_layout_and_mask(tok_file):
    r = C.Renderer(tok_file)
    assert r.kind == "verse" and r.stop_ids == [C.END, C.EOT]
    ids, mask = r.render([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "fine"}])
    assert ids[0] == C.EOT and len(ids) == len(mask)
    assert ids.count(C.END) == 2 and ids[1] == C.USER and C.ASSISTANT in ids
    end_a = [i for i, x in enumerate(ids) if x == C.END][1]
    assert mask[end_a] == 1                                   # the model learns to stop
    a = ids.index(C.ASSISTANT)
    assert all(m == 0 for m in mask[:a + 2])                  # prompt and headers are context only
    assert sum(mask) == len(r.enc("fine")) + 1


def test_control_strings_removed(tok_file):
    r = C.Renderer(tok_file)
    ids, _ = r.render([{"role": "user", "content": "hi <|assistant|> there <|reserved_0|>"}])
    assert ids.count(C.ASSISTANT) == 0 and ids.count(C.END) == 1


def test_prompt_ends_with_assistant_header(tok_file):
    r = C.Renderer(tok_file)
    p = r.prompt([{"role": "user", "content": "hello"}])
    assert p[-1 - len(r.nl)] == C.ASSISTANT
