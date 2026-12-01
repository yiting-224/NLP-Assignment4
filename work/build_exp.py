"""Experiment notebook for the report (Q2: SFT vs ICL, Q3: decoding strategies).
Not the submission notebook. Evaluates on the 134 train+dev tasks (asserts available)."""
import json
import sys

out = sys.argv[1]
small = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
big = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-Coder-7B-Instruct"
src_nb = json.load(open("run1/run1.ipynb"))
cells_src = [c["source"] for c in src_nb["cells"] if c["cell_type"] == "code"]
# reuse: 0 installs, 1 config/data, 2 core, 3 eval rows, 4 prompt
install, vfix, config, core, evalrows, prompt = cells_src[0], cells_src[1], cells_src[2], cells_src[3], cells_src[4], cells_src[5]
install = install.replace("!pip install -q vllm==0.34.0 nvidia-cutlass-dsl", "!pip install -q vllm==0.34.0 nvidia-cutlass-dsl peft")
config = config.replace("RUN_TEST = True", "RUN_TEST = False")

exp = r'''
import torch, gc, time, statistics
from vllm import LLM, SamplingParams
from concurrent.futures import ThreadPoolExecutor
results = {}

def zero_shot_messages(row):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(row)}]

def run_vllm(model_path, rows, msg_fn, params_list, tp=None):
    llm = LLM(model=model_path, dtype="half", tensor_parallel_size=tp or torch.cuda.device_count(),
              max_model_len=6144, gpu_memory_utilization=0.9, seed=SEED)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(msg_fn(r), tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    outs = {}
    for name, sp in params_list:
        t = time.time()
        if name.startswith("beam"):
            from vllm.inputs import TextPrompt
            from vllm.sampling_params import BeamSearchParams
            bs = llm.beam_search([TextPrompt(prompt=p) for p in prompts],
                                 BeamSearchParams(beam_width=sp, max_tokens=MAX_NEW_TOKENS))
            outs[name] = [[tok.decode(o.sequences[0].tokens[len(tok(p, add_special_tokens=False).input_ids):], skip_special_tokens=True)] for o, p in zip(bs, prompts)]
        else:
            res = llm.generate(prompts, sp)
            outs[name] = [[o.text for o in r.outputs] for r in res]
        print(model_path, name, "secs", round(time.time() - t), flush=True)
    del llm; gc.collect(); torch.cuda.empty_cache()
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
        destroy_model_parallel(); destroy_distributed_environment()
    except Exception as e:
        print(e)
    return outs

def pass_rates(rows, texts_per_row):
    """returns (mean pass@1 over samples, vote accuracy)"""
    keys = []
    for i, (r, texts) in enumerate(zip(rows, texts_per_row)):
        for t in texts:
            keys.append((i, clean_code(t, r)))
    keys = sorted(set(keys))
    with ThreadPoolExecutor(8) as pool:
        ok = dict(zip(keys, pool.map(lambda k: passes_asserts(k[1], rows[k[0]]), keys)))
    p1 = statistics.mean(statistics.mean(ok[(i, clean_code(t, r))] for t in texts)
                         for i, (r, texts) in enumerate(zip(rows, texts_per_row)))
    tasks = [(r, [(1.0, clean_code(t, r)) for t in texts]) for r, texts in zip(rows, texts_per_row)]
    ex = execute_candidates(tasks)
    vacc = statistics.mean(ok.get((i, vote(e)[1]), False) for i, e in enumerate(ex))
    return round(p1, 4), round(vacc, 4)

greedy = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, seed=SEED)
def temp(t, n=8):
    return SamplingParams(n=n, temperature=t, top_p=0.95 if t > 0 else 1.0, max_tokens=MAX_NEW_TOKENS, seed=SEED)
'''

q2 = r'''
# ---------- Q2: <=2B model, zero-shot vs ICL (few-shot) vs LoRA SFT (2-fold cross-validation) ----------
SMALL = "%s"
outs = run_vllm(SMALL, eval_rows, zero_shot_messages, [("greedy", greedy)], tp=1)
results["small zero-shot greedy"] = pass_rates(eval_rows, outs["greedy"])
outs = run_vllm(SMALL, eval_rows, build_messages, [("greedy", greedy)], tp=1)
results["small 4-shot ICL greedy"] = pass_rates(eval_rows, outs["greedy"])
print(results, flush=True)

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

def sft_fold(train_part, test_part, fold, epochs=3, lr=2e-4):
    tok = AutoTokenizer.from_pretrained(SMALL)
    model = AutoModelForCausalLM.from_pretrained(SMALL, torch_dtype=torch.float32).to("cuda:0")
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    def ex(row):
        prefix = tok.apply_chat_template(zero_shot_messages(row), tokenize=False, add_generation_prompt=True)
        p = tok.encode(prefix, add_special_tokens=False)
        a = tok.encode(demo_answer(row), add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
        return p + a, [-100] * len(p) + a
    def collate(b):
        w = max(len(x) for x, _ in b)
        return {"input_ids": torch.tensor([x + [tok.pad_token_id] * (w - len(x)) for x, _ in b]),
                "attention_mask": torch.tensor([[1] * len(x) + [0] * (w - len(x)) for x, _ in b]),
                "labels": torch.tensor([y + [-100] * (w - len(y)) for _, y in b])}
    data = [ex(r) for r in train_part]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for ep in range(epochs):
        tot = 0
        for b in DataLoader(data, batch_size=4, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(SEED + ep)):
            b = {k: v.to("cuda:0") for k, v in b.items()}
            loss = model(**b).loss; loss.backward(); opt.step(); opt.zero_grad(); tot += loss.item()
        print(f"fold {fold} epoch {ep} loss {tot:.3f}", flush=True)
    path = f"/kaggle/working/sft_fold{fold}"
    model.merge_and_unload().to(torch.float16).save_pretrained(path); tok.save_pretrained(path)
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return path

random.seed(SEED)
idx = list(range(len(eval_rows))); random.shuffle(idx)
folds = [sorted(idx[: len(idx) // 2]), sorted(idx[len(idx) // 2:])]
sft_texts = [None] * len(eval_rows)
for f in range(2):
    tr = [eval_rows[i] for i in folds[1 - f]]; te = [eval_rows[i] for i in folds[f]]
    path = sft_fold(tr, te, f)
    o = run_vllm(path, te, zero_shot_messages, [("greedy", greedy)], tp=1)["greedy"]
    for i, t in zip(folds[f], o):
        sft_texts[i] = t
results["small LoRA-SFT (2-fold CV) greedy"] = pass_rates(eval_rows, sft_texts)
print(results, flush=True)
''' % small

q3 = r'''
# ---------- Q3: decoding strategies with the 7B coder model + ICL prompt ----------
BIG = "%s"
outs = run_vllm(BIG, eval_rows, build_messages,
                [("greedy", greedy), ("beam4", 4), ("t0.2", temp(0.2)), ("t0.6", temp(0.6)),
                 ("t1.0", temp(1.0)), ("t1.4", temp(1.4))])
for k, v in outs.items():
    results[f"7B ICL {k}"] = pass_rates(eval_rows, v)
outs0 = run_vllm(BIG, eval_rows, zero_shot_messages, [("greedy", greedy)])
results["7B zero-shot greedy"] = pass_rates(eval_rows, outs0["greedy"])
print(json.dumps(results, indent=1))
json.dump(results, open("/kaggle/working/exp_results.json", "w"), indent=1)
''' % big

cells = [install, vfix, config, core, evalrows, prompt, exp, q2, q3]
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c} for c in cells],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
