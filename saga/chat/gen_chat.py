"""Chat-turn generation for N3 (2026-11-27): the next assistant reply for each item's messages, same engine setup as
distill_gen2_en_s.py (one long-lived AsyncLLM, continuous submission, resumable OUT.done, SHARD / NSHARD for several engines on
one GPU). Teacher non-thinking, sampling as the distillation runs. Gates (distill_gen_en.py helpers): finished ('stop'), not
looping (loop_reason), repetition share <= 0.2, no refusal opener, English unless the item allows another language (lang_ok);
instruction constraints are verified afterwards with the IFEval checkers (verify_n3.py, /opt/vllm-venv).
Env: TEACHER, NOMM, UTIL, MAXSEQS, MAXTOK (2048), INFLIGHT, SHARD, NSHARD. usage: gen_chat.py IN.jsonl OUT.jsonl"""
import asyncio, json, os, re, sys, time


def _gen():
    IN, OUT = sys.argv[1], sys.argv[2]
    _argv = sys.argv; sys.argv = [_argv[0], 'en_textbook', '/dev/null', '0', '0']
    src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
    dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg); sys.argv = _argv
    items = [json.loads(l) for l in open(IN)]
    SH, NSH = int(os.environ.get('SHARD', '0')), int(os.environ.get('NSHARD', '1'))
    if NSH > 1: OUT = f'{OUT}.s{SH}'
    done = set()
    if os.path.exists(OUT + '.done'): done = {l.strip() for l in open(OUT + '.done') if l.strip()}
    todo = [it for i, it in enumerate(items) if i % NSH == SH and it['id'] not in done]
    print('GENCHAT total', len(items), 'todo', len(todo), flush=True)
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    D = os.environ['TEACHER']; tok = AutoTokenizer.from_pretrained(D)
    kw = dict(model=D, max_model_len=8192, gpu_memory_utilization=float(os.environ.get('UTIL', '0.46')),
              max_num_seqs=int(os.environ.get('MAXSEQS', '1024')), max_num_batched_tokens=32768, enable_prefix_caching=True, seed=20261127,
              kv_cache_dtype='fp8')
    if os.environ.get('NOMM') != '1': kw['limit_mm_per_prompt'] = {'image': 0, 'video': 0}
    sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.5, max_tokens=int(os.environ.get('MAXTOK', '2048')))
    REF = re.compile(r"as an ai|i cannot|i can't help|i'm sorry, but", re.I)

    async def main():
        eng = AsyncLLM.from_engine_args(AsyncEngineArgs(**kw))
        fo = open(OUT, 'a'); fd = open(OUT + '.done', 'a'); fdr = open(OUT + '.drops', 'a')
        st = {}; kept = [0]; fin = [0]; ntok = [0]; t0 = time.time(); sem = asyncio.Semaphore(int(os.environ.get('INFLIGHT', '4096')))

        async def one(it):
            async with sem:
                p = tok.apply_chat_template(it['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                last = None
                async for o in eng.generate(p, sp, request_id=it['id']): last = o
                x = last.outputs[0]; t = x.text.strip(); why = None
                if '</think>' in t: t = t.split('</think>')[-1].strip()
                if x.finish_reason != 'stop': why = 'cut'
                elif len(t) < 2: why = 'empty'
                elif dg['loop_reason'](t): why = 'loop'
                elif dg['rep_frac'](t) > 0.2: why = 'repeat'
                elif REF.search(t[:200]): why = 'refusal'
                elif not it.get('lang_ok') and (dg['CJK'].search(t) or dg['foreign_letters'](t) > 0.02): why = 'lang'
                if why:
                    st[why] = st.get(why, 0) + 1; st[it['kind'] + ':' + why] = st.get(it['kind'] + ':' + why, 0) + 1
                    fdr.write(json.dumps(dict(id=it['id'], kind=it['kind'], why=why, text=t[:4000]), ensure_ascii=False) + '\n')
                else:
                    r = dict(it); r['messages'] = it['messages'] + [dict(role='assistant', content=t)]
                    fo.write(json.dumps(r, ensure_ascii=False) + '\n'); kept[0] += 1; ntok[0] += len(x.token_ids)
                fd.write(it['id'] + '\n'); fin[0] += 1

        async def report():
            while True:
                await asyncio.sleep(60); fo.flush(); fd.flush(); fdr.flush()
                print('GENCHAT', fin[0], '/', len(todo), f'kept={kept[0]} out_tok_s={round(ntok[0] / (time.time() - t0))}', json.dumps(st), flush=True)
        rep = asyncio.create_task(report())
        await asyncio.gather(*(one(it) for it in todo))
        rep.cancel(); fo.close(); fd.close(); fdr.close()
        print('GENCHAT_DONE', kept[0], ntok[0], round(time.time() - t0), 's', json.dumps(st), flush=True)
    asyncio.run(main())


if __name__ == '__main__':
    _gen()
