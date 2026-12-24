#!/usr/bin/env python3
"""pt_reference.py: the training step of PTEngine (pt_engine.py) written with plain PyTorch autograd, for any device.

PTEngine is the fast path: a hand-written forward and backward pass with fused kernels, made for a 15B model on one GPU. This class
has the same interface, so the trainers (pt_sft.train, pt_dpo.train) run unchanged on top of it:

    named         [(name, parameter)] of the trained groups (the optimizer's list)      n_train   their parameter count
    step(tokens, weights, denom, backward)   loss = sum(weights * nll) / denom; gradients are added to .grad of the trained groups;
                  returns (loss contribution, supervised tokens). With keep_nll = [] it also appends the per-token NLL of the
                  supervised positions (row-major order), which DPO uses for the per-row log-probabilities.
    zero_grads()  reorder_experts(tokens)  delta_state()

The model is anything that maps token ids (B, T) to logits (B, T, V), or to an object with .logits, and whose parameter names follow
the Epode layout (emb, blocks.<i>.attn / n1 / n2 / ffn ..., norm), such as epode_infer.modeling_epode.EpodeForCausalLM. It is used for
the tiny CPU pipeline (Tiny Epode in the epode repository) and as a reference to check the fast engine against.
"""
import torch
import torch.nn.functional as F
from pt_engine import GROUPS, group_of


class ReferenceEngine:
    def __init__(s, model, train=("attn", "norm", "shared", "dense", "emb")):
        bad = [g for g in train if g not in GROUPS]
        if bad: raise ValueError(f"unknown parameter groups {bad} (known: {GROUPS})")
        s.m, s.train, s.keep_nll = model, tuple(train), None
        s.named = []
        for n, p in model.named_parameters():
            on = group_of(n) in s.train
            p.requires_grad_(on)
            if on: s.named.append((n, p))
        s.n_train = sum(p.numel() for _, p in s.named)
        s.ensure_grads()

    def ensure_grads(s):
        for _, p in s.named:
            if p.grad is None: p.grad = torch.zeros_like(p.data)

    def zero_grads(s):
        for _, p in s.named: p.grad.zero_()

    def reorder_experts(s, tokens):
        """PTEngine sorts experts by load for its kernels; nothing to do here."""

    def step(s, tokens, weights=None, denom=None, backward=True):
        s.ensure_grads()
        with torch.set_grad_enabled(backward):
            out = s.m(tokens)
            logits = (out.logits if hasattr(out, "logits") else out)[:, :-1].float()
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1), reduction="none").view(tokens.size(0), -1)
            w = torch.ones_like(nll) if weights is None else weights.to(nll.dtype)
            n = int((w != 0).sum())
            loss = (w * nll).sum() / (float(denom) if denom is not None else max(1, n))
            if backward: loss.backward()
        if s.keep_nll is not None:
            s.keep_nll.append(nll.detach().reshape(-1)[w.reshape(-1).nonzero().squeeze(1)])
        return float(loss.detach()), n

    def delta_state(s):
        """The trained tensors (CPU copies), by parameter name."""
        return {n: p.detach().cpu().clone() for n, p in s.named}
