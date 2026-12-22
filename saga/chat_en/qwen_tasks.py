#!/usr/bin/env python3
"""qwen_tasks.py MODE IN_JSONL OUT_JSONL (A40, vLLM, Qwen3-8B local judge, 2026-12-09; constraint checker + knowledge-error fixes).
Run with a vLLM venv (/opt/rrl/venv, read-only) and caches forced to /opt. One process per GPU; IN_JSONL lines are {"id", ...}.
MODE
  extract  {"id", "prompt"} -> {"id", "spec": [{"id": <IFEval instruction id>, "kwargs": {...}}] | null}
           converts a tulu-3 persona IF request into IFEval checker specs; the reply is then verified by lm-eval's own IFEval checker
           (if_check.py) - the LLM only reads the request, the counting is done by code. No thinking (structured task).
  judge    {"id", "prompt", "reply"} -> {"id", "pass": bool, "why"}: does the reply satisfy every explicit constraint of the request?
           For smol-constraints prompts (free-form constraints the IFEval checker has no class for). Thinking on.
  factfix  {"id", "prompt", "reply"} -> {"id", "verdict": "ok" | "fixed" | "drop", "errors": [...], "fixed": str | null}
           fact-checks the reply; clear factual errors (wrong dates, names, attributions, numbers, causal claims) are corrected with a
           minimal edit that keeps every other word, so the self-distilled style stays; replies that are wrong at their core -> drop.
           Thinking on. Accepted downstream only if the edit is small (sd_postfix.py)."""
import json, os, re, sys
from vllm import LLM, SamplingParams
MODE, INP, OUT = sys.argv[1:4]
M = os.environ.get("QWEN", "/opt/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218")
rows = [json.loads(l) for l in open(INP)]
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: done.add(json.loads(l)["id"])
        except Exception: pass
rows = [r for r in rows if r["id"] not in done]
SPEC_DOC = """IFEval instruction ids and their kwargs (use exactly these names):
keywords:existence {"keywords": [str]}  - must include these words
keywords:frequency {"keyword": str, "frequency": int, "relation": "at least"|"less than"}  - a word appears N times
keywords:forbidden_words {"forbidden_words": [str]}  - must not use these words
keywords:letter_frequency {"letter": str, "let_frequency": int, "let_relation": "at least"|"less than"}
language:response_language {"language": ISO 639-1 code}
length_constraints:number_sentences {"num_sentences": int, "relation": "at least"|"less than"}
length_constraints:number_paragraphs {"num_paragraphs": int}  - paragraphs separated by the markdown divider ***
length_constraints:number_words {"num_words": int, "relation": "at least"|"less than"}
length_constraints:nth_paragraph_first_word {"num_paragraphs": int, "nth_paragraph": int, "first_word": str}  - paragraphs separated by two new lines
detectable_content:number_placeholders {"num_placeholders": int}  - placeholders in square brackets like [name]
detectable_content:postscript {"postscript_marker": "P.S." | "P.P.S"}
detectable_format:number_bullet_lists {"num_bullets": int}  - exactly N markdown bullets
detectable_format:constrained_response {}  - answer with one of "My answer is yes.", "My answer is no.", "My answer is maybe."
detectable_format:number_highlighted_sections {"num_highlights": int}  - at least N *highlighted* sections
detectable_format:multiple_sections {"section_spliter": str, "num_sections": int}  - sections marked like "Section 1"
detectable_format:json_format {}  - the whole output is JSON
detectable_format:title {}  - a title in double angular brackets <<title>>
combination:two_responses {}  - two responses separated by ******
combination:repeat_prompt {"prompt_to_repeat": str}  - first repeat the request word for word
startend:end_checker {"end_phrase": str}  - end with this exact phrase
change_case:capital_word_frequency {"capital_frequency": int, "capital_relation": "at least"|"less than"}  - words in ALL CAPS
change_case:english_capital {}  - everything in English capital letters
change_case:english_lowercase {}  - everything in English lowercase
punctuation:no_comma {}
startend:quotation {}  - wrap the whole response in double quotation marks"""
EXTRACT_SYS = ("You turn a writing request into machine-checkable constraints for the IFEval checker.\n" + SPEC_DOC + "\n\n"
               "Output only a JSON list of {\"id\": ..., \"kwargs\": {...}} for the constraints the request states explicitly. Map wording "
               "to the closest id: 'no more than N' / 'fewer than N' -> \"less than\" N+1 or N as written ('less than' is strict: no more than 5 "
               "-> less than 6); 'at least N' / 'N or more' -> \"at least\". 'exactly N words/sentences' cannot be expressed: use two entries "
               "(at least N, less than N+1). 'N paragraphs' without the *** divider wording -> use length_constraints:nth_paragraph_first_word "
               "only when a first word is required; otherwise skip paragraph counts. Skip constraints you cannot express (style, tone, audience). "
               "If nothing is checkable, output [].")
JUDGE_SYS = ("You check whether a response follows every explicit constraint of a request (length, format, words to use or avoid, number "
             "of items, ending, case, language, structure). Ignore quality and style that the request does not constrain. Count carefully. "
             "Answer with only JSON: {\"pass\": true|false, \"why\": \"<one short sentence>\"}.")
FACT_SYS = ("You are a careful fact-checker. Check the assistant reply for clear factual errors: wrong dates, names, places, numbers, "
            "attributions, definitions, wrong arithmetic or reasoning, or false causal/scientific claims. Do not count opinions, advice, "
            "simplifications or unverifiable details as errors, and do not flag things you are not sure about. When the user asks for "
            "role-play, a persona, fiction or any creative text, invented details inside it are NOT errors.\n"
            "If there is no clear error: {\"verdict\": \"ok\", \"errors\": []}.\n"
            "If there are clear errors that a minimal edit can fix: {\"verdict\": \"fixed\", \"errors\": [\"<what was wrong -> right>\"], "
            "\"fixed\": \"<the full reply with only the wrong parts corrected; keep every other word, the formatting and the length>\"}.\n"
            "If the reply is wrong at its core (the main answer is false or invented): {\"verdict\": \"drop\", \"errors\": [...]}.\n"
            "Output only the JSON.")


def chat(sys_, user, think):
    return [{"role": "system", "content": sys_}, {"role": "user", "content": user}], think


if MODE == "extract":
    convs = [chat(EXTRACT_SYS, "Request:\n" + r["prompt"], False) for r in rows]
elif MODE == "judge":
    convs = [chat(JUDGE_SYS, f"Request:\n{r['prompt']}\n\nResponse:\n{r['reply']}", True) for r in rows]
else:
    convs = [chat(FACT_SYS, f"User message:\n{r['prompt']}\n\nAssistant reply:\n{r['reply']}", True) for r in rows]
llm = LLM(model=M, dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.82")),
          enable_prefix_caching=True, seed=0)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=t) for c, t in convs]
sp = SamplingParams(temperature=0.6 if MODE != "extract" else 0.0, top_p=0.95, top_k=20, max_tokens=6144 if MODE != "extract" else 1024)


def parse(text):
    t = re.sub(r"(?s)<think>.*?</think>", "", text).strip()
    t = re.sub(r"^```(json)?|```$", "", t.strip()).strip()
    try: return json.loads(t)
    except Exception:
        m = re.search(r"(\{.*\}|\[.*\])", t, re.S)
        if m:
            try: return json.loads(m.group(1))
            except Exception: return None
    return None


with open(OUT, "a") as f:
    for b in range(0, len(rows), 512):
        outs = llm.generate(prompts[b:b + 512], sp)
        for r, o in zip(rows[b:b + 512], outs):
            j = parse(o.outputs[0].text); fin = o.outputs[0].finish_reason
            if MODE == "extract": rec = dict(id=r["id"], spec=j if isinstance(j, list) else None)
            elif MODE == "judge": rec = dict(id=r["id"], reply=r["reply"], **({"pass": bool(j.get("pass")), "why": j.get("why")} if isinstance(j, dict) else {"pass": None, "why": f"unparsed ({fin})"}))
            else: rec = dict(id=r["id"], **({"verdict": j.get("verdict"), "errors": j.get("errors", []), "fixed": j.get("fixed")} if isinstance(j, dict) else {"verdict": None, "errors": [], "fixed": None, "note": f"unparsed ({fin})"}))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush(); print(f"{MODE} {min(b + 512, len(rows))}/{len(rows)}", flush=True)
print("QWEN_DONE", MODE, flush=True)
