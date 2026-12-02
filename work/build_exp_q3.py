"""Q3-only experiment notebook (decoding strategies), rerun after hw4-exp's vLLM beam_search hung for 11.5 h.
Beam search now uses Hugging Face transformers generate(num_beams=k) on the 1.5B coder; temperature sweeps use vLLM.
Results are written to /kaggle/working/exp_q3.json after every configuration, so a timeout loses nothing.
Not the submission notebook. (Written with the help of Claude, a generative AI assistant; see report Q5.)"""
import json
import sys

out = sys.argv[1]
small = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
big = "Qwen/Qwen2.5-Coder-7B-Instruct"
src_nb = json.load(open("run1/run1.ipynb"))
cells_src = [c["source"] for c in src_nb["cells"] if c["cell_type"] == "code"]
install, vfix, config, core, evalrows, prompt = cells_src[:6]
config = config.replace("RUN_TEST = True", "RUN_TEST = False")

exp = r'''
import torch, gc, time, statistics
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
BUDGET = 10.5 * 3600
results = {}
def save(key, val):
    results[key] = val
    print(key, val, "elapsed", round(time.time() - T0), flush=True)
    json.dump(results, open("/kaggle/working/exp_q3.json", "w"), indent=1)

def zero_shot_messages(row):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(row)}]

def pass_rates(rows, texts_per_row):
    """returns (mean pass@1 over samples, accuracy of execution-based majority vote)"""
    keys = sorted({(i, clean_code(t, r)) for i, (r, texts) in enumerate(zip(rows, texts_per_row)) for t in texts})
    with ThreadPoolExecutor(8) as pool:
        ok = dict(zip(keys, pool.map(lambda k: passes_asserts(k[1], rows[k[0]]), keys)))
    p1 = statistics.mean(statistics.mean(ok[(i, clean_code(t, r))] for t in texts)
                         for i, (r, texts) in enumerate(zip(rows, texts_per_row)))
    tasks = [(r, [(1.0, clean_code(t, r)) for t in texts]) for r, texts in zip(rows, texts_per_row)]
    ex = execute_candidates(tasks)
    vacc = statistics.mean(ok.get((i, vote(e)[1]), False) for i, e in enumerate(ex))
    return round(p1, 4), round(vacc, 4)
'''

beam = r'''
# ---------- Q3a: beam search width (Hugging Face transformers, 1.5B coder, 4-shot ICL prompt) ----------
from transformers import AutoTokenizer, AutoModelForCausalLM
SMALL = "%s"
tok = AutoTokenizer.from_pretrained(SMALL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.float16).to("cuda:0").eval()
prompts = [tok.apply_chat_template(build_messages(r), tokenize=False, add_generation_prompt=True) for r in eval_rows]
for width, bs in [(1, 16), (2, 8), (4, 4), (8, 2)]:
    if time.time() - T0 > BUDGET / 2:
        print("skip beam", width, "(time)"); continue
    t = time.time(); texts = []
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, num_beams=width, num_return_sequences=1, early_stopping=True,
                                 max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id)
        texts += [[tok.decode(g[enc.input_ids.shape[1]:], skip_special_tokens=True)] for g in gen]
    save(f"1.5B ICL beam{width}", pass_rates(eval_rows, texts) + (round(time.time() - t),))
del model; gc.collect(); torch.cuda.empty_cache()
''' % small

temps = r'''
# ---------- Q3b: sampling temperature (vLLM), 1.5B and 7B coder, 4-shot ICL prompt, n=8 samples ----------
from vllm import LLM, SamplingParams
def sp(t, n=8):
    return SamplingParams(n=1 if t == 0 else n, temperature=t, top_p=0.95 if t > 0 else 1.0,
                          max_tokens=MAX_NEW_TOKENS, seed=SEED)
for name, path, tp in [("1.5B", "%s", 1), ("7B", "%s", torch.cuda.device_count())]:
    if time.time() - T0 > BUDGET:
        break
    llm = LLM(model=path, dtype="half", tensor_parallel_size=tp, max_model_len=6144, gpu_memory_utilization=0.9, seed=SEED)
    tk = llm.get_tokenizer()
    prompts = [tk.apply_chat_template(build_messages(r), tokenize=False, add_generation_prompt=True) for r in eval_rows]
    for t in [0.0, 0.2, 0.6, 1.0, 1.4]:
        if time.time() - T0 > BUDGET:
            break
        st = time.time()
        res = llm.generate(prompts, sp(t))
        save(f"{name} ICL T={t}", pass_rates(eval_rows, [[o.text for o in r.outputs] for r in res]) + (round(time.time() - st),))
    del llm; gc.collect(); torch.cuda.empty_cache()
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
        destroy_model_parallel(); destroy_distributed_environment()
    except Exception as e:
        print(e)
print(json.dumps(results, indent=1))
''' % (small, big)

cells = [install, vfix, config, core, evalrows, prompt, exp, beam, temps]
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c} for c in cells],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
