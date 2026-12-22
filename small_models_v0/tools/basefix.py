from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
d = Path("/opt/epode_release/_basefix"); r = "Epode/Canto-3.3B-Base"
readme = (d / "README.md").read_text()
note = """### Tokenizer note (fixed 2026-11-28)

The model was trained with tiktoken's `cl100k_base`. The earlier `tokenizer.json` in this repository used the pre-tokenizer
pattern `\\p{N}{1,3}+`, which the Hugging Face tokenizers regex engine reads as "one or more groups of up to 3 digits", so
numbers of 4 or more digits were split differently from cl100k (about 6% of our evaluation texts were affected). The
pattern is now `\\p{N}{1,3}`, and `tokenizer.json` matches tiktoken on all 11,794 texts we checked. The model weights are
unchanged. If you scored this model through the Hugging Face tokenizer before this fix, numbers with 4+ digits were
tokenized off-distribution.

"""
assert "### Tokenizer note" not in readme
i = readme.index("## Architecture")
readme = readme[:i] + note + readme[i:]
(d / "README.fixed.md").write_text(readme)
api = HfApi()
c = api.create_commit(r, operations=[CommitOperationAdd("tokenizer.json", str(d / "tokenizer.json")),
                                     CommitOperationAdd("README.md", str(d / "README.fixed.md"))],
                      commit_message="Fix tokenizer.json number splitting to match tiktoken cl100k (weights unchanged)")
print("COMMIT", c.oid[:10], c.commit_url)
