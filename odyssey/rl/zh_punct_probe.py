#!/usr/bin/env python3
"""zh_punct_probe.py CKPT CFG TOKENIZER OUT_JSON (H200, 2026-12-16): does the model write Chinese with half-width punctuation or
traditional characters? The Chinese web data is about 60 % half-width-punctuated and the Chinese reference group about 29 %
traditional (zh_audit2). Two measurements on Chinese prompts: (1) next-token probability of a full-width comma against a half-width
comma right after a clause, for prompts without any punctuation and for prompts that already contain full-width punctuation;
(2) 4 sampled continuations of 96 tokens per prompt (temperature 0.8, nucleus 0.95): share of half-width clause punctuation between
Chinese characters and share of traditional marker characters in the generated text."""
import json, re, sys, torch
CK, CFG, TOKJ, OUT = sys.argv[1:5]
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
from tokenizers import Tokenizer
tok = Tokenizer.from_file(TOKJ); enc = lambda s: tok.encode(s, add_special_tokens=False).ids
BARE = ["中国的四大发明包括造纸术", "春天来了", "这篇文章主要讨论了人工智能的发展历程", "根据牛顿第二定律", "小明今天早上起得很晚", "在过去的十年里", "为了提高学生的阅读能力", "长江是中国最长的河流", "如果明天下雨", "随着互联网技术的普及", "他推开门走进房间", "从经济学的角度来看", "这家公司成立于一九九八年", "虽然实验结果并不理想", "医生建议患者每天坚持锻炼", "北京是中华人民共和国的首都", "在这个问题上", "当我们谈论教育公平的时候", "唐朝是中国历史上最繁荣的朝代之一", "由于连日暴雨", "首先我们需要明确一点", "水在一个标准大气压下加热到一百摄氏度时", "她一边听音乐", "对于初学者来说", "科学家们经过多年研究发现", "这本书的作者认为", "每到周末", "不管遇到什么困难", "光合作用是植物利用光能", "会议结束以后"]
CTX = ["近年来，我国新能源汽车产业发展迅速。据统计，去年全年销量再创新高", "鲁迅先生的小说，语言凝练而深刻。在《故乡》一文中", "学习数学，最重要的是理解概念；其次", "各位同学，大家好！今天我们要学习的内容是函数的单调性。首先", "他抬头看了看天，叹了一口气，说：“看来今天是走不成了。”话音刚落", "地球围绕太阳公转，周期约为三百六十五天。与此同时", "这项研究表明，睡眠不足会影响记忆力；长期熬夜", "记者从市教育局获悉，今年秋季学期起，全市中小学将推行新的课后服务方案。按照方案", "古人云：“读万卷书，行万里路。”这句话的意思是", "在市场经济条件下，价格由供求关系决定。当供给大于需求时"]
m = build(CK, CFG); FW = enc("，"); HW = enc(","); res = {"ckpt": CK, "comma_full_ids": FW, "comma_half_ids": HW}
def nextp(prompts):
    out = []
    with torch.no_grad():
        for p in prompts:
            t = torch.tensor([[0] + enc(p)], device="cuda"); lg = m(input_ids=t).logits[0, -1].float(); pr = torch.softmax(lg, -1)
            out.append((pr[FW[0]].item(), pr[HW[0]].item()))
    return out
for name, ps in (("bare", BARE), ("fullwidth_context", CTX)):
    r = nextp(ps); f = sum(a for a, _ in r) / len(r); h = sum(b for _, b in r) / len(r)
    res["next_" + name] = dict(p_full=f, p_half=h, half_share=h / max(f + h, 1e-9), half_wins=sum(1 for a, b in r if b > a), n=len(r))
    print(f"NEXT {name}: mean P(full-width comma) {f:.4f}, mean P(half-width comma) {h:.4f}, half share {h / max(f + h, 1e-9):.3f}, half-width more likely in {sum(1 for a, b in r if b > a)}/{len(r)} prompts", flush=True)
HALF = re.compile(r"(?<=[一-鿿])[,;:!?](?=[一-鿿])"); FULL = re.compile(r"[，；：！？]")
TR = set("們這個為說時國會學對發經還過種東開關門問間後來裡書長見車頭進"); SM = set("们这个为说时国会学对发经还过种东开关门问间后来里书长见车头进")
def gen(prompts, k=4, n=96):
    outs = []
    with torch.no_grad():
        for p in prompts:
            ids = [0] + enc(p); t = torch.tensor([ids] * k, device="cuda")
            o = m.generate(input_ids=t, attention_mask=torch.ones_like(t), max_new_tokens=n, do_sample=True, temperature=0.8, top_p=0.95, eos_token_id=[0], pad_token_id=0)
            for r in range(k):
                g = o[r, len(ids):].tolist(); e = next((q for q, x in enumerate(g) if x == 0), None); outs.append(tok.decode(g[:e] if e is not None else g))
    return outs
for name, ps in (("bare", BARE), ("fullwidth_context", CTX)):
    o = gen(ps); t = "".join(o); h = len(HALF.findall(t)); f = len(FULL.findall(t)); tr = sum(1 for c in t if c in TR); sm = sum(1 for c in t if c in SM)
    dh = sum(1 for x in o if len(HALF.findall(x)) > len(FULL.findall(x)))
    res["gen_" + name] = dict(half=h, full=f, half_share=h / max(h + f, 1), trad_share=tr / max(tr + sm, 1), outputs_mostly_half=dh, n=len(o), examples=o[:6])
    print(f"GEN {name}: half-width clause marks {h}, full-width {f}, half share {h / max(h + f, 1):.3f}; outputs mostly half-width {dh}/{len(o)}; traditional share {tr / max(tr + sm, 1):.3f}", flush=True)
    for x in o[:3]: print("   EX", " ".join(x.split())[:150], flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1); print("ZHPROBE_DONE", flush=True)
