"""Configuration of the Epode mixture-of-experts language models (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B).

Field names follow the training code: d = hidden size, n_head / n_kv = query / key-value heads, n_dense = leading
dense layers (FFN dense_ff), n_exp routed experts (FFN exp_ff) with moe_top_k active plus one shared expert
(FFN shared_ff), window = sliding-window size, global_every = a global-attention layer every n-th layer (and the
last), softcap = logit soft-cap, emb_scale = input embedding scale (None = sqrt(d)), rope_theta_global = RoPE base
of the global layers (0 = same as rope_theta)."""
from transformers import PretrainedConfig


class EpodeConfig(PretrainedConfig):
    model_type = 'epode'

    def __init__(self, vocab_size=65536, d=2048, n_layer=24, n_head=16, n_kv=4, head_dim=128, n_dense=1, dense_ff=6144,
                 n_exp=44, moe_top_k=4, exp_ff=1024, shared_ff=2048, seq=4096, window=1024, global_every=4, rope_theta=1e5,
                 rope_theta_global=0.0, softcap=30.0, emb_scale=None, bos_token_id=0, eos_token_id=0, pad_token_id=0, **kw):
        self.vocab_size, self.d, self.n_layer, self.n_head, self.n_kv, self.head_dim = vocab_size, d, n_layer, n_head, n_kv, head_dim
        self.n_dense, self.dense_ff, self.n_exp, self.moe_top_k, self.exp_ff, self.shared_ff = n_dense, dense_ff, n_exp, moe_top_k, exp_ff, shared_ff
        self.seq, self.window, self.global_every, self.rope_theta, self.rope_theta_global, self.softcap = seq, window, global_every, rope_theta, rope_theta_global, softcap
        self.hidden_size, self.num_hidden_layers, self.num_attention_heads, self.num_key_value_heads = d, n_layer, n_head, n_kv
        self.max_position_embeddings = seq
        self.emb_scale = emb_scale
        kw.setdefault('tie_word_embeddings', True)
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, pad_token_id=pad_token_id, **kw)
