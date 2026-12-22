"""Build the Kaggle notebook for the LLM-judge stage (one model per notebook).
usage: python build_judge_nb.py OUT.ipynb ITEMS.json MODEL [--max-tokens N] [--max-model-len N] [--time-budget S]
(Written with the help of Claude, a generative AI assistant; see report Q5.)"""
import argparse, base64, gzip, json
p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("items"); p.add_argument("model")
p.add_argument("--max-tokens", type=int, default=6144)
p.add_argument("--max-model-len", type=int, default=9216)
p.add_argument("--time-budget", type=int, default=38700)
p.add_argument("--chunk", type=int, default=64)
p.add_argument("--max-num-seqs", type=int, default=0)
a = p.parse_args()
items = json.load(open(a.items))
blob = base64.b64encode(gzip.compress(json.dumps(items).encode())).decode()
cells = []
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
code(r"""
# LLM-judge stage: a thinking model picks among disagreeing execution clusters.
# (Code written with the help of Claude, a generative AI assistant; see report Q5.)
!pip uninstall -q -y torchao
!pip install -q vllm==0.34.0 nvidia-cutlass-dsl
""")
code(open("vllm_fix.py").read())
code(f"""
import json, gzip, base64, time, gc
T0 = time.time()
MODEL = {json.dumps(a.model)}
MAX_TOKENS, MAX_MODEL_LEN, TIME_BUDGET, CHUNK, SEED = {a.max_tokens}, {a.max_model_len}, {a.time_budget}, {a.chunk}, 2026
ITEMS = json.loads(gzip.decompress(base64.b64decode("{blob}")))
prompts_meta = [(d["task_id"], s) for d in ITEMS for s in range(len(d["items"]))]
print(len(ITEMS), "tasks", len(prompts_meta), "judge prompts")
""")
code(r"""
import torch
from vllm import LLM, SamplingParams
kw = {"max_num_seqs": %d} if %d else {}
llm = LLM(model=MODEL, dtype="half", tensor_parallel_size=torch.cuda.device_count(), max_model_len=MAX_MODEL_LEN,
          gpu_memory_utilization=0.92, seed=SEED, **kw)
tok = llm.get_tokenizer()
prompts, sps = [], []
for d in ITEMS:
    for s, (msgs, order) in enumerate(d["items"]):
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True))
        sps.append(SamplingParams(n=1, temperature=0.6, top_p=0.95, top_k=20, max_tokens=MAX_TOKENS, seed=SEED + s))
out, longest = [], 0.0
for c in range(0, len(prompts), CHUNK):
    if time.time() - T0 + 1.2 * longest > TIME_BUDGET:
        print("time budget reached after", c, "prompts", flush=True); break
    tc = time.time()
    res = llm.generate(prompts[c:c + CHUNK], sps[c:c + CHUNK])
    out += [r.outputs[0].text for r in res]
    longest = max(longest, time.time() - tc)
    json.dump({"model": MODEL, "meta": prompts_meta[:len(out)], "texts": out}, open("/kaggle/working/judge_raw.json", "w"))
    print("prompts done", len(out), "elapsed", round(time.time() - T0), flush=True)
print("finished", len(out), "of", len(prompts))
""" % (a.max_num_seqs, a.max_num_seqs))
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(a.out, "w"), indent=1)
print("wrote", a.out, "blob chars", len(blob))
