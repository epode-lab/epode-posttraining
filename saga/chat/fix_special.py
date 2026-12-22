"""Special-token initialisation for Saga 7B chat training (2026-11-27). Lesson from Note / Verse / Canto: untrained end-of-turn
and role tokens keep the model from learning to stop. In x24q the chat end-of-turn <|reserved_0|> (id 9, END_ID saga7b) has the
norm of an untrained row (2.62), user / assistant are barely trained (cos 0.785 with each other), think tokens untrained.
  id 9 END         <- copy of the document-end row <|eot|> (id 0)
  id 4 <|user|>    <- mean of the word rows 'User', ' User', 'user'
  id 5 <|assistant|> <- mean of 'Assistant', ' Assistant', ' assistant'
  id 7 <|think|>   <- mean of 'Think', 'think', ' think';   id 8 <|/think|> <- mean of '/', 'think'
system (id 6) is already trained (norm 4.31) and is left as is. Embedding and head are tied in Saga (emb.base.weight is head.weight);
both keys are written. usage: [FIX_MODE=end_only] fix_special.py IN.pt OUT.pt"""
import sys, torch
IN, OUT = sys.argv[1:3]
ck = torch.load(IN, map_location='cpu', weights_only=False); sd = ck['model'] if 'model' in ck else ck
keys = [k for k in ('emb.base.weight', 'head.weight', 'emb.weight') if k in sd]
W = sd[keys[0]]; assert W.shape[0] == 65536, W.shape
for k in keys[1:]: assert torch.equal(sd[k], W), f'{k} not tied'
src = {9: [0], 4: [7061, 6500, 2642], 5: [19004, 25769, 13910], 7: [27259, 21625, 1699], 8: [46, 21625]}
import os
if os.environ.get('FIX_MODE') == 'end_only':   # F3 (2026-11-27): the full fix cost HumanEval 56 -> 48 / 164 in F1 and F2; keep x24q's
    src = {k: v for k, v in src.items() if k in (9, 7, 8)}   # partly trained role rows, fix only END and the think tokens
before = W[:10].float().norm(dim=1)
new = {i: W[ids].float().mean(0).to(W.dtype) for i, ids in src.items()}
for k in keys:
    for i, v in new.items(): sd[k][i] = v
after = sd[keys[0]][:10].float().norm(dim=1)
for i in range(10): print(f'id {i}: norm {before[i]:.3f} -> {after[i]:.3f}')
torch.save(ck, OUT); print('FIX_SPECIAL_WRITTEN', OUT, keys)
