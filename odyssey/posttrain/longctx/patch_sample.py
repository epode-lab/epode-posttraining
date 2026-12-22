#!/usr/bin/env python3
"""patch_sample.py MODELING_FILE: temperature sampling inside the fast generation path of an Epode modeling file.

generate(..., sample_temperature=T) keeps everything of the fast greedy path (static KV buffers, one CUDA graph, fused step) and replaces
the argmax by Gumbel-max sampling on the soft-capped logits: token = argmax(logits / T + Gumbel noise), i.e. a draw from softmax(logits / T),
independent per row and per step (torch's CUDA generator is graph-safe: every replay draws new noise). No top-k / top-p. Without the
argument the path is unchanged (greedy). Used for on-policy sampling in RL (K samples per prompt = the prompt repeated K times in the batch).
Every anchor must match exactly; the original is kept as FILE.orig_before_sample."""
import os, sys
p = sys.argv[1]; s = open(p).read()
if "sample_temperature" in s: print("already patched:", p); sys.exit(0)


def rep(s, old, new, count=1):
    assert s.count(old) == count, f"anchor found {s.count(old)} times, expected {count}: {old[:80]!r}"
    return s.replace(old, new)


G = "torch.log(-torch.log(torch.rand_like({z}).clamp_(1e-20, 1.0)))"
s = rep(s, "        B = input_ids.size(0) if input_ids is not None else 0\n        am = attention_mask if attention_mask is not None",
        "        B = input_ids.size(0) if input_ids is not None else 0\n        temp = kw.pop('sample_temperature', None)          # > 0: Gumbel-max sampling in the fast path\n        am = attention_mask if attention_mask is not None")
s = rep(s, "        first = (o.logits[:, -1]).argmax(-1)\n",
        "        if temp:\n            z0 = o.logits[:, -1].float()\n            first = (z0 / float(temp) - " + G.format(z="z0") + ").argmax(-1)\n        else:\n            first = (o.logits[:, -1]).argmax(-1)\n")
s = rep(s, "        st['gen'].fill_(pad_id); st['gen'][:, 0] = first\n", "        st['gen'].fill_(pad_id); st['gen'][:, 0] = first\n        if temp:\n            st['temp'] = float(temp)\n")
s = rep(s, "        nxt = logits.argmax(-1)\n        st['out'].copy_(nxt); st['tok'].copy_(nxt[:, None]); st['pos'].add_(1); st['wpos'].add_(1)\n        if 'wmax' in st:",
        "        if st.get('temp'):                             # a draw from softmax(soft-capped logits / temperature)\n            zc = c.softcap * torch.tanh(logits.float() / c.softcap)\n            nxt = (zc / st['temp'] - " + G.format(z="zc") + ").argmax(-1)\n        else:\n            nxt = logits.argmax(-1)\n        st['out'].copy_(nxt); st['tok'].copy_(nxt[:, None]); st['pos'].add_(1); st['wpos'].add_(1)\n        if 'wmax' in st:")
s = rep(s, "        nxt = logits[:, -1].argmax(-1)\n",
        "        if st.get('temp'):\n            zl = logits[:, -1]\n            nxt = (zl / st['temp'] - " + G.format(z="zl") + ").argmax(-1)\n        else:\n            nxt = logits[:, -1].argmax(-1)\n")
s = rep(s, "            return super().generate(input_ids=input_ids, attention_mask=attention_mask, max_length=max_length,",
        "            if temp:\n                raise ValueError('sample_temperature needs the fast generation path (CUDA, left padding, batch within the fused limit)')\n"
        "            return super().generate(input_ids=input_ids, attention_mask=attention_mask, max_length=max_length,")
if not os.path.exists(p + ".orig_before_sample"): open(p + ".orig_before_sample", "w").write(open(p).read())
tmp = p + ".tmp_sample"; open(tmp, "w").write(s); compile(s, p, "exec"); os.replace(tmp, p); print("patched:", p)
