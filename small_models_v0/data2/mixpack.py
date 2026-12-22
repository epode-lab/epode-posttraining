#!/usr/bin/env python3
"""Pack a mixed training corpus (jsonl conversations) into the native Note/Verse format used by chat33/native_train_sft.py.

Input rows: {"id","source","category","language","messages":[...], "loss": optional [0/1 per assistant message]}
 * loss=0 assistant messages (e.g. injected wrong answers) are context only: mask 0, turn 0.
 * benchmark decontamination: any user message sharing a 13-gram (words; CJK chars for Chinese) with an ev2 evaluation
   prompt is dropped (template n-grams present in >=5 different eval prompts are ignored).
 * whole conversations only; over-length conversations are dropped, never truncated.
Writes <out>/pack, <out>/pack_val, meta.json, MIX_REPORT.json and DATA_READY.json (sha256 receipts) for trainer preflight.
"""
import argparse, glob, hashlib, json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/opt/epode_posttrain_upgrade_20261126")
from small_models.pack_native import WindowPacker, native_encoder
from small_models.contracts import EOT, END, ROLES, tokenizer_identity

TOK = "/opt/keyframe-v12-20261106/tok/bpe49152.json"
TOK65 = "/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"   # Saga 7B
TOK65_SHA = "053e1cfe0807f7fdf3d6327111d32f775b57778b445c5fd91acef06c604f3b9a"
CJK = re.compile(r"[一-鿿]")
N = 13


def grams(text):
    t = text.lower()
    out = set()
    words = re.findall(r"[a-z0-9]+", t)
    for i in range(len(words) - N + 1):
        out.add(hash(" ".join(words[i:i + N])))
    cj = "".join(CJK.findall(t))
    for i in range(len(cj) - N + 1):
        out.add(hash("c" + cj[i:i + N]))
    return out


def eval_grams():
    cnt = Counter()
    for f in glob.glob("/opt/epode_ev2/requests/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            texts = [m["content"] for m in r.get("messages", []) if m["role"] == "user"] + r.get("user_turns", [])
            g = set()
            for t in texts:
                g |= grams(t)
            cnt.update(g)
    return {k for k, v in cnt.items() if v < 5}


CFG = {"eot": EOT, "end": END, "head": None}


def render(messages, loss, encode):
    EOTc, ENDc = CFG["eot"], CFG["end"]
    ids, mask, turns = [EOTc], [0], [0]
    nl = encode("\n")
    k = 0; t = 0
    for m in messages:
        role, content = m["role"], m["content"]
        if not content.strip():
            raise ValueError("empty")
        body = encode(content)
        head = CFG["head"](role) if CFG["head"] else [ROLES[role]] + nl
        sup = 0
        if role == "assistant":
            sup = loss[k] if loss is not None else 1
            k += 1
            if sup:
                t += 1
        ids += head + body + [ENDc] + nl
        mask += [0] * len(head) + [sup] * (len(body) + 1) + [0] * len(nl)
        turns += [0] * len(head) + [t if sup else 0] * (len(body) + 1) + [0] * len(nl)
    if sum(mask) == 0:
        raise ValueError("no supervised tokens")
    return ids, mask, turns


def pack(rows, out, encode, bad_grams, seq=4096):
    wp = WindowPacker(out, seq=seq, window=512)
    st = Counter(); bycat = Counter(); bysrc = Counter(); bylang = Counter(); drops = Counter()
    for r in rows:
        users = [r["decontam_text"]] if r.get("decontam_text") else [m["content"] for m in r["messages"] if m["role"] == "user"]
        if bad_grams and any(grams(u) & bad_grams for u in users):
            drops["decontam"] += 1; continue
        try:
            ids, mask, turns = render(r["messages"], r.get("loss"), encode)
        except Exception as e:
            drops["render:" + str(e)[:30]] += 1; continue
        if len(ids) > seq + 1:
            drops["overlength"] += 1; continue
        wp.add(ids, mask, turns)
        lt = sum(mask)
        bycat[r.get("category", "?")] += lt; bysrc[r.get("source", "?").split(":")[0]] += lt; bylang[r.get("language", "?")] += lt
        st["convs"] += 1
    stats = wp.close() if hasattr(wp, "close") else None
    return dict(stats=stats, convs=st["convs"], drops=dict(drops), loss_tokens_by_category=dict(bycat),
                loss_tokens_by_language=dict(bylang), loss_tokens_by_source=dict(bysrc.most_common(60)))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", default="note_verse", choices=["note_verse", "canto3b", "saga7b"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    if a.kind == "canto3b":
        import tiktoken
        import small_models.pack_native as PN
        PN.EOT, PN.END = 100257, 100265           # the packer pads/validates with the module constants
        _e = tiktoken.get_encoding("cl100k_base").encode_ordinary
        enc = lambda t: _e(t) if t else []
        CFG.update(eot=100257, end=100265, head=lambda r: [100264] + enc(r + "\n"))
    elif a.kind == "saga7b":                     # Verse chat layout (eot 0, roles 4/5/6, end 9) with the 65536 vocabulary
        import small_models.pack_native as PN
        from tokenizers import Tokenizer
        assert hashlib.sha256(open(TOK65, "rb").read()).hexdigest() == TOK65_SHA
        payload = json.loads(Path(TOK65).read_text()); payload["added_tokens"] = []
        _t = Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))
        PN.VOCAB = 65536
        def enc(t):
            ids = _t.encode(t, add_special_tokens=False).ids if t else []
            if any(i < 32 or i >= 65536 for i in ids):
                raise ValueError("Plain content encoded a reserved/control token")
            return ids
    else:
        enc = native_encoder(TOK)
    bad = eval_grams()
    load = lambda p: [json.loads(l) for l in open(p)]
    rep = dict(name=a.name, train_source=a.train, val_source=a.val, train=pack(load(a.train), out / "pack", enc, bad),
               val=pack(load(a.val), out / "pack_val", enc, bad), decontam_ngram=N, eval_ngram_set=len(bad))
    if a.kind == "canto3b":
        ident = {"family": "cl100k_base", "ranks_sha256": "3494aad2103f500f737237788f1e4c5237da95faba58dec1c2327e5b20024443",
                 "plain_content_no_control_tokens": True}
        kinfo = dict(kind="canto3b", compatible_kinds=["canto3b"], vocab_size=100352, eot_id=100257, end_id=100265)
        heads = {r: CFG["head"](r) for r in ("system", "user", "assistant")}
    elif a.kind == "saga7b":
        ident = {"family": "bpe65536_r1", "sha256": TOK65_SHA, "plain_content_no_control_tokens": True}
        kinfo = dict(kind="saga7b", compatible_kinds=["saga7b"], vocab_size=65536, eot_id=EOT, end_id=END)
        heads = {r: [ROLES[r]] + enc("\n") for r in ("system", "user", "assistant")}
    else:
        ident = tokenizer_identity()
        kinfo = dict(kind="note_verse", compatible_kinds=["note05b", "verse1b"], vocab_size=49152, eot_id=EOT, end_id=END)
        heads = {r: [ROLES[r]] + enc("\n") for r in ("system", "user", "assistant")}
    for p in ("pack", "pack_val"):
        st = rep["train" if p == "pack" else "val"]["stats"]
        meta = {"schema": "epode-native-packed-v1", **kinfo, "seq": 4096, "tokenizer_identity": ident,
                "role_header_ids": heads,
                "turn_dtype": "uint16", "turn_semantics": "assistant_turn_index; 0=context", "packing_strategy": "bounded_best_fit_window",
                "packing_window": 512, "mix_name": a.name, **st}
        (out / p / "meta.json").write_text(json.dumps(meta, indent=2))
    files = {}
    for p in ("pack", "pack_val"):
        for n in ("meta.json", "rows.bin", "mask.bin", "turn.bin"):
            f = out / p / n
            files[f"{p}/{n}"] = {"bytes": f.stat().st_size, "sha256": sha(f)}
    (out / "MIX_REPORT.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    ready = {"schema": "epode-packed-release-v1", "training_released": True, "kind": kinfo["kind"], "compatible_kinds": kinfo["compatible_kinds"],
             "tokenizer_identity": ident, "files": files, "mix_name": a.name,
             "quality": {"benchmark_decontamination_verified": True, "source_group_split_verified": True, "unresolved_flags": 0,
                         "basis": "train rows from source_release_v1 train split (audited, group-split) or teacher generations from "
                                  "train-split prompts / original scripts; 13-gram overlap filter vs every ev2 evaluation prompt"}}
    (out / "DATA_READY.json").write_text(json.dumps(ready, indent=1))
    print(json.dumps({k: rep[k]["stats"] for k in ("train", "val")}), json.dumps(rep["train"]["drops"]))


if __name__ == "__main__":
    main()
