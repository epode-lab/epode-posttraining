import json, sys, tiktoken
from tokenizers import Tokenizer
p = sys.argv[1]
t = json.load(open(p))
rx = t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
assert rx.count("\\p{N}{1,3}+") == 1
t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = rx.replace("\\p{N}{1,3}+", "\\p{N}{1,3}")
json.dump(t, open(p, "w"), ensure_ascii=False)
# compare plain-text encoding with tiktoken on many training/eval texts
enc = tiktoken.get_encoding("cl100k_base")
hf = Tokenizer.from_file(p)
texts = []
for fn in ("/opt/epode_ev2/requests/chat_open.jsonl", "/opt/epode_ev2/requests/ifeval.jsonl", "/opt/epode_ev2/requests/gsm8k.jsonl",
           "/opt/epode_ev2/requests/humanevalplus.jsonl"):
    for l in open(fn):
        r = json.loads(l)
        texts += [m["content"] for m in r.get("messages", [])]
for i, l in enumerate(open("/opt/epode_data2/mix/s3_canto/src/train.jsonl")):
    if i >= 3000: break
    texts += [m["content"] for m in json.loads(l)["messages"]]
bad = [x for x in texts if hf.encode(x, add_special_tokens=False).ids != enc.encode_ordinary(x)]
print("TOKFIX texts", len(texts), "mismatch", len(bad), repr(bad[0][:200]) if bad else "")
