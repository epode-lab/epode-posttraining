"""render_rows.py TOKENIZER.json ROWS.jsonl OUT_TRAIN.jsonl [MAX_LEN] [REPEAT] — render text rows ({"messages": [...]}) to the
trainer format ({"ids","mask","src","id"}) with the model's own chat format. Rows longer than MAX_LEN are dropped."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_render import Renderer


def main(tok, inp, out, max_len=2048, repeat=1):
    R = Renderer(tok); n = d = 0
    with open(out, "w") as f:
        for l in open(inp):
            r = json.loads(l); ids, mask = R.render(r["messages"])
            if len(ids) > max_len or sum(mask) == 0:
                d += 1; continue
            line = json.dumps(dict(ids=ids, mask=mask, src=r.get("src") or r.get("id", "x").rsplit("_", 1)[0], id=r.get("id"))) + "\n"
            for _ in range(repeat):
                f.write(line)
            n += 1
    print(json.dumps(dict(rendered=n, dropped=d, repeat=repeat)))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 2048, int(a[5]) if len(a) > 5 else 1)
