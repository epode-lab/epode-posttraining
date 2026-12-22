"""vrun.py if_round.py ARGS... | onpolicy_gen.py ARGS... — run the sampler with generation through vgen (vLLM server)."""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformers, vgen, onpolicy_gen
onpolicy_gen.gen = vgen.gen                                            # if_round.sample imports gen from onpolicy_gen at call time
transformers.AutoModelForCausalLM.from_pretrained = staticmethod(lambda *a, **k: vgen._Stub())
script = sys.argv[1]; sys.argv = sys.argv[1:]
if script.endswith("onpolicy_gen.py"):
    onpolicy_gen.main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[sys.argv.index("--max-rows") + 1]) if "--max-rows" in sys.argv else 10**9,
                      int(sys.argv[sys.argv.index("--samples") + 1]) if "--samples" in sys.argv else 0,
                      float(sys.argv[sys.argv.index("--temperature") + 1]) if "--temperature" in sys.argv else 0.8)
else:
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(script)), run_name="__main__")
