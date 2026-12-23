from pathlib import Path
import shutil
R = Path("/opt/epode_posttrain_upgrade_20261126/chat33")
def sub(p, old, new):
    s = p.read_text(); assert s.count(old) == 1, (p, old[:70], s.count(old))
    bak = p.with_name(p.name + ".bak_saga")
    if not bak.exists(): shutil.copy(p, bak)
    p.write_text(s.replace(old, new))
c = R / "contracts.py"
sub(c, '    "canto3b": {"vocab_size": 100352, "eot_id": 100257, "end_id": 100265, "seq": 4096},\n}',
       '    "canto3b": {"vocab_size": 100352, "eot_id": 100257, "end_id": 100265, "seq": 4096},\n'
       '    "saga7b": {"vocab_size": 65536, "eot_id": 0, "end_id": 9, "seq": 4096},\n}\n'
       'TOKENIZER_65536_SHA256 = "053e1cfe0807f7fdf3d6327111d32f775b57778b445c5fd91acef06c604f3b9a"')
sub(c, '''            raise ValueError("49152-vocabulary tokenizer token mapping is not the verified native mapping")
    elif identity''', '''            raise ValueError("49152-vocabulary tokenizer token mapping is not the verified native mapping")
    elif kind == "saga7b":
        if identity.get("family") != "bpe65536_r1" or identity.get("sha256") != TOKENIZER_65536_SHA256:
            raise ValueError("Saga 65536-vocabulary tokenizer mapping is not the verified native mapping")
    elif identity''')
sub(c, 'if kind in ("note05b", "verse1b") and np.any(mask[np.isin(ids, [4, 5, 6])]):',
       'if kind in ("note05b", "verse1b", "saga7b") and np.any(mask[np.isin(ids, [4, 5, 6])]):')
t = R / "native_train_sft.py"
sub(t, 'if kind in ("note05b", "verse1b") and model.head.weight is not emb:',
       'if kind in ("note05b", "verse1b", "saga7b") and model.head.weight is not emb:')
k = R / "regression_v1/native_tokenizer.py"
sub(k, 'if kind not in ("note05b", "verse1b", "canto3b"):', 'if kind not in ("note05b", "verse1b", "canto3b", "saga7b"):')
sub(k, '''        if hashlib.sha256(path.read_bytes()).hexdigest() != NATIVE_49152_SHA:
            raise ValueError("49152 mapping differs from native training")''', '''        saga = kind == "saga7b"
        if hashlib.sha256(path.read_bytes()).hexdigest() != (SAGA_65536_SHA if saga else NATIVE_49152_SHA):
            raise ValueError("native tokenizer mapping differs from native training")''')
sub(k, '        vocab, eot, end = 49152, 0, 9\n', '        vocab, eot, end = (65536 if saga else 49152), 0, 9\n')
sub(k, '        identity = {"family": "bpe49152", "sha256": NATIVE_49152_SHA}',
       '        identity = {"family": "bpe65536_r1", "sha256": SAGA_65536_SHA} if saga else {"family": "bpe49152", "sha256": NATIVE_49152_SHA}')
sub(k, 'CL100K_RANKS_SHA = "', 'SAGA_65536_SHA = "053e1cfe0807f7fdf3d6327111d32f775b57778b445c5fd91acef06c604f3b9a"\nCL100K_RANKS_SHA = "')
print("patched")
