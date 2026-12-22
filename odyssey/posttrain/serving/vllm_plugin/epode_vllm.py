"""epode_vllm.py (RTX PRO 6000 pod, 2026-12-17): Odyssey 15B (Epode MoE) for vLLM, for fast verified-reasoning sampling.

Same math as model_np2/modeling_epode.py (the evaluation model), written with vLLM's paged attention and fused MoE:
  * tied embedding scaled by sqrt(d); fp32 residual stream; RMSNorm in fp32 with fp32 epsilon; final norm -> bf16 -> head;
    logits soft-capped 30 * tanh(z / 30)
  * attention: fused [q; gate] and [k; v] projections (bf16), per-head RMSNorm on q and k (fp32) and RoPE in fp32, GQA 24/4,
    output multiplied by sigmoid(gate); value residual from layer 1 on: v <- lerp(v, v_layer0, lam); local layers use a
    1,024-token sliding window and theta 1e5, global layers (every 4th and the last) full attention and theta 1e6
  * layers 0-1 dense SwiGLU; layers 2-25 MoE: router logits in fp32 from the fp32 normed input, sigmoid scores, top-2 by
    score + balancing bias, weights = chosen scores renormalised (vLLM grouped top-k with one group, sigmoid, correction bias),
    80 SwiGLU experts in vLLM's fused MoE kernel plus one shared SwiGLU expert
Parameter names follow the training checkpoints (emb.base.* -> emb.*), so convert_to_vllm.py only renames and splits files.
Register before creating the engine: ModelRegistry.register_model("EpodeForCausalLM", "epode_vllm:EpodeForCausalLM").
Multi-GPU (2026-12-22): routed experts load through vLLM's expert weight loader when the parameter is sharded, so
--tensor-parallel-size N (experts split along the intermediate dim; attention, dense layers and the shared expert replicated)
and --data-parallel-size N --enable-expert-parallel (experts split across GPUs) both load."""
from collections.abc import Iterable
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.sequence import IntermediateTensors

EPS = torch.finfo(torch.float32).eps


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * self.weight


def lin(n_in, n_out):
    return nn.Linear(n_in, n_out, bias=False, dtype=torch.bfloat16)


def rope(x, pos, inv):                                  # x (N, H, D) fp32, pos (N,)
    f = pos.float()[:, None] * inv                      # (N, D/2)
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class EpodeAttention(nn.Module):
    def __init__(self, c, layer, cache_config, prefix):
        super().__init__()
        self.H, self.KV, self.hd = c.n_head, c.n_kv, c.head_dim
        self.wqg = lin(c.d, 2 * self.H * self.hd)
        self.wkv = lin(c.d, 2 * self.KV * self.hd)
        self.wo = lin(self.H * self.hd, c.d)
        self.qn, self.kn = Norm(self.hd), Norm(self.hd)
        self.lam = nn.Parameter(torch.tensor(0.5, dtype=torch.float32), requires_grad=False) if layer > 0 else None
        is_global = (layer % c.global_every == c.global_every - 1) or layer == c.n_layer - 1
        theta = (c.rope_theta_global or c.rope_theta) if is_global else c.rope_theta
        self.register_buffer("inv", 1.0 / (theta ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd)), persistent=False)
        self.attn = Attention(self.H, self.hd, self.hd ** -0.5, num_kv_heads=self.KV, cache_config=cache_config,
                              per_layer_sliding_window=None if is_global else c.window, prefix=f"{prefix}.attn")

    def forward(self, h32, positions, v1):
        N = h32.size(0); x16 = h32.to(torch.bfloat16)
        q, g = self.wqg(x16).split(self.H * self.hd, -1)
        k, v = self.wkv(x16).split(self.KV * self.hd, -1)
        q = rope(self.qn(q.view(N, self.H, self.hd)), positions, self.inv)
        k = rope(self.kn(k.view(N, self.KV, self.hd)), positions, self.inv)
        v = v.view(N, self.KV, self.hd)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), self.lam)
        y = self.attn(q.to(torch.bfloat16).reshape(N, -1), k.to(torch.bfloat16).reshape(N, -1), v.to(torch.bfloat16).reshape(N, -1))
        y = y.view(N, self.H * self.hd) * torch.sigmoid(g)
        return self.wo(y).float(), v1


class EpodeMLP(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.w13, self.w2 = lin(d, 2 * ff), lin(ff, d)

    def forward(self, x16):
        a, b = self.w13(x16).chunk(2, -1)
        return self.w2(F.silu(a) * b)


class EpodeMoE(nn.Module):
    def __init__(self, c, prefix):
        super().__init__()
        self.router = nn.Parameter(torch.empty(c.n_exp, c.d, dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(c.n_exp, dtype=torch.float32), requires_grad=False)
        self.shared = EpodeMLP(c.d, c.shared_ff)
        self.experts = FusedMoEFactory(num_experts=c.n_exp, top_k=c.moe_top_k, hidden_size=c.d, intermediate_size=c.exp_ff,
                                       params_dtype=torch.bfloat16, renormalize=True, use_grouped_topk=True, num_expert_group=1,
                                       topk_group=1, scoring_func="sigmoid", e_score_correction_bias=self.bias,
                                       router_logits_dtype=torch.float32, prefix=f"{prefix}.experts")

    def forward(self, h32):
        h16 = h32.to(torch.bfloat16)
        logits = F.linear(h32, self.router)                                  # fp32, as the reference router
        out = self.experts(hidden_states=h16, router_logits=logits)
        return out.float() + self.shared(h16).float()


class EpodeBlock(nn.Module):
    def __init__(self, c, layer, cache_config, prefix):
        super().__init__()
        self.n1, self.n2 = Norm(c.d), Norm(c.d)
        self.attn = EpodeAttention(c, layer, cache_config, f"{prefix}.attn")
        self.is_moe = layer >= c.n_dense
        self.ffn = EpodeMoE(c, f"{prefix}.ffn") if self.is_moe else EpodeMLP(c.d, c.dense_ff)

    def forward(self, x, positions, v1):
        a, v1 = self.attn(self.n1(x), positions, v1)
        x = x + a
        h = self.n2(x)
        return x + (self.ffn(h) if self.is_moe else self.ffn(h.to(torch.bfloat16)).float()), v1


class EpodeForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        c = vllm_config.model_config.hf_config
        self.config = c
        self.emb = nn.Embedding(c.vocab_size, c.d, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList([EpodeBlock(c, i, vllm_config.cache_config, f"blocks.{i}") for i in range(c.n_layer)])
        self.norm = Norm(c.d)
        self.scale, self.cap = math.sqrt(c.d), float(c.softcap)

    def embed_input_ids(self, input_ids):
        return self.emb(input_ids)

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor,
                intermediate_tensors: IntermediateTensors | None = None, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        x = (inputs_embeds if inputs_embeds is not None else self.emb(input_ids)).float() * self.scale
        v1 = None
        for b in self.blocks:
            x, v1 = b(x, positions, v1)
        return self.norm(x).to(torch.bfloat16)

    def compute_logits(self, hidden_states):
        z = F.linear(hidden_states.to(torch.bfloat16), self.emb.weight).float()
        return self.cap * torch.tanh(z / self.cap)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters()); done = set()
        for name, w in weights:
            if name == "head.weight":                                         # tied to the embedding
                continue
            if name.startswith("emb.base."):
                name = "emb." + name[len("emb.base."):]
            if name.endswith(".ffn.w13") or name.endswith(".ffn.w2"):           # routed experts (E, 2F, d) / (E, d, F)
                pre, kind = name.rsplit(".", 1)
                moe = self.get_submodule(pre)
                for n, p in moe.experts.named_parameters():
                    if n.endswith(f"{kind}_weight"):
                        break
                else:
                    raise KeyError(f"no expert parameter for {name}: {[n for n, _ in moe.experts.named_parameters()]}")
                if p.shape == w.shape:                                         # one GPU: the whole tensor at once
                    p.data.copy_(w.to(p.dtype))
                else:                                                          # tensor or expert parallel: vLLM's loader slices
                    load = p.weight_loader                                     # the intermediate dim per rank and keeps local experts
                    full = f"{pre}.experts.{n}"
                    if kind == "w13":                                          # [gate; up] rows, gate first (silu(gate) * up)
                        F_ = w.shape[1] // 2
                        for e in range(w.shape[0]):
                            load(p, w[e, :F_], full, shard_id="w1", expert_id=e)
                            load(p, w[e, F_:], full, shard_id="w3", expert_id=e)
                    else:
                        for e in range(w.shape[0]):
                            load(p, w[e], full, shard_id="w2", expert_id=e)
                done.add(f"{pre}.experts.{n}")
                continue
            if name not in params:
                raise KeyError(f"unexpected weight {name}")
            p = params[name]
            assert p.shape == w.shape, (name, tuple(p.shape), tuple(w.shape))
            p.data.copy_(w.to(p.dtype)); done.add(name)
        return done


if os.environ.get("EPODE_VLLM_COMPILE", "1") == "1":       # torch.compile + piecewise CUDA graphs over the whole decoder
    EpodeForCausalLM = support_torch_compile(EpodeForCausalLM)
