"""Build the HW4 Kaggle notebook (code cells + report) from the pieces below.

Usage: python build_nb.py OUT.ipynb [--models a,b] [--nsamples N] [--dev 0/1] [--limit K]
"""
import argparse
import json

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--models", default="Qwen/Qwen3.5-9B,Qwen/Qwen2.5-Coder-7B-Instruct")
p.add_argument("--nsamples", type=int, default=12)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--dev", type=int, default=1)
p.add_argument("--test", type=int, default=1)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--report", default="")
p.add_argument("--extra", default="")
p.add_argument("--thinking", default="")          # models run with enable_thinking=True
p.add_argument("--think-n", type=int, default=4)  # samples per task for thinking models (no greedy)
p.add_argument("--max-new-tokens", type=int, default=1024)
p.add_argument("--think-max-tokens", type=int, default=7168)
p.add_argument("--max-model-len", type=int, default=6144)
p.add_argument("--test-ids", default="")
p.add_argument("--time-budget", type=int, default=10 * 3600)   # seconds of notebook time before generation stops
p.add_argument("--chunk", type=int, default=96)                 # rows per generation chunk (thinking models)
args = p.parse_args()

core = open("core.py").read()

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md("""
# HW4 Code Generation — execution-verified self-consistency with ≤10B LLMs (in-context learning, no gradient)

Pipeline (all inference on Kaggle GPU T4 x2, internet ON to download open weights from Hugging Face):

1. For each task, build a few-shot chat prompt. The few-shot demonstrations are the most similar `train.jsonl` tasks (TF-IDF retrieval), and the prompt also shows the concrete argument tuples from the task's own `inputs`, so the model sees the argument types it will be called with.
2. Generate one greedy and several sampled solutions per task with each LLM (vLLM).
3. Run every candidate inside the official WASI sandbox on the task inputs.
4. Group candidates by their output vectors and pick the outputs that most candidates agree on. This is execution-based majority voting, a form of self-consistency.

Generative AI usage: Claude (Anthropic) was used as a coding assistant to help write this notebook. See the Report section below.
""")

code(r"""
# Install the inference engine and the sandbox that the sample code uses.
# (Code written with the help of Claude, a generative AI assistant; see report Q5.)
!pip uninstall -q -y torchao
!pip install -q vllm==0.34.0 nvidia-cutlass-dsl
!pip install -q wasi-python==0.1.6 wasmtime==51.0.0
""")

code(open("vllm_fix.py").read())

code(f"""
import csv, json, os, re, time, gc, random
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")
COMPETITION_SLUG = "nthu-nlp-2026-assignment-4-code-generation"
DATA_DIR = KAGGLE_INPUT / "competitions" / COMPETITION_SLUG
if not DATA_DIR.is_dir():
    DATA_DIR = KAGGLE_INPUT / COMPETITION_SLUG

# ---- configuration ----
MODELS = {json.dumps(args.models.split(","))}      # at most 3 language models in total
N_SAMPLES = {args.nsamples}          # sampled candidates per task and per model (plus 1 greedy)
TEMPERATURE = {args.temperature}
TOP_P = 0.95
MAX_NEW_TOKENS = {args.max_new_tokens}
THINKING_MODELS = {json.dumps([m for m in args.thinking.split(",") if m])}   # reasoning ("thinking") mode on
THINK_N = {args.think_n}            # sampled reasoning traces per task for thinking models
THINK_MAX_TOKENS = {args.think_max_tokens}
MAX_MODEL_LEN = {args.max_model_len}
TEST_IDS = {repr(json.load(open(args.test_ids)) if args.test_ids else None)}
TIME_BUDGET = {args.time_budget}   # seconds: stop starting new generation chunks after this (Kaggle 12h limit)
CHUNK = {args.chunk}
T0 = time.time()
N_SHOTS = 4
RUN_DEV = {bool(args.dev)}
RUN_TEST = {bool(args.test)}
LIMIT = {args.limit}                 # debug: only the first LIMIT tasks (0 = all)
SEED = 2026
SKIP_FAILED_MODELS = False
LLM_KWARGS = {{}}
THINK_SAMPLING = {{}}   # per-model overrides of the thinking sampling parameters (model-card recommendations)
{args.extra}

def read_jsonl(name):
    with (DATA_DIR / name).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

questions = read_jsonl("test.jsonl")
train_rows = read_jsonl("train.jsonl")
dev_rows = read_jsonl("dev.jsonl")
template_path = DATA_DIR / "sample_submission.csv"
if template_path.is_file():
    with template_path.open(encoding="utf-8-sig", newline="") as f:
        template = list(csv.DictReader(f))
    by_id = {{row["task_id"]: row for row in questions}}
    questions = [by_id[row["task_id"]] for row in template]
if TEST_IDS:
    by_task = {{q["task_id"]: q for q in questions}}
    questions = [by_task[t] for t in TEST_IDS]   # keep the given (priority) order
if LIMIT:
    questions = questions[:LIMIT]
print(len(questions), len(train_rows), len(dev_rows))
""")

md("## Sandbox execution, candidate extraction and voting")
code(core)

code(r"""
# Dev-style evaluation set: train+dev tasks with inputs parsed from their asserts.
# (train tasks are evaluated leave-one-out: a task never sees itself as a demonstration.)
eval_rows = []
for r in train_rows + dev_rows:
    r = dict(r)
    r["inputs"] = inputs_from_asserts(r)
    if r["inputs"]:
        eval_rows.append(r)
eval_rows = eval_rows[globals().get("EVAL_START", 0):]   # optional: resume a partial dev run
if globals().get("EVAL_IDS"):   # optional: only these dev tasks (e.g. the ones a new voter could still change)
    eval_rows = [r for r in eval_rows if r["task_id"] in set(EVAL_IDS)]
if LIMIT:
    eval_rows = eval_rows[:LIMIT]
print("eval tasks:", len(eval_rows))
""")

md("## Prompt: retrieved few-shot demonstrations + the concrete call arguments")
code(r"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def describe(row):
    return row["prompt"].split("Implement this Python function:")[0].strip()

pool = train_rows
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(
    [describe(r) for r in pool + dev_rows + questions])
pool_matrix = vectorizer.transform([describe(r) for r in pool])

SYSTEM = (
    "You are an expert Python programmer. Write a correct, self-contained Python 3 function for the task. "
    "Use the exact function name and parameters from the given signature, and only the Python standard library. "
    "Follow the task description literally, including its stated rules and edge cases; when the description is "
    "ambiguous, choose the most common, conventional interpretation. Return the value (do not print it). "
    "Answer with a single ```python code block containing the full function and any imports; no tests, no explanation."
)

def as_call(inp):
    # "([1, 2],)" -> "([1, 2])" so the line reads like a normal function call
    inp = inp.strip()
    return inp[:-2] + ")" if inp.endswith(",)") else inp

def user_message(row):
    calls = "\n".join(row["entry_point"] + as_call(inp) for inp in row["inputs"][:6])
    return (row["prompt"].rstrip() + "\n\nThe function will be called like this (positional arguments):\n" + calls)

def demo_answer(row):
    return "```python\n" + row["code"].strip().replace("\t", "    ") + "\n```"

def shots_for(row):
    sims = cosine_similarity(vectorizer.transform([describe(row)]), pool_matrix)[0]
    order = sims.argsort()[::-1]
    picks = []
    for i in order:
        if pool[i]["task_id"] == row["task_id"]:
            continue
        cand = dict(pool[i]); cand["inputs"] = inputs_from_asserts(cand) or []
        picks.append(cand)
        if len(picks) == N_SHOTS:
            break
    return picks[::-1]  # most similar demonstration closest to the query

def build_messages(row):
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots_for(row):
        msgs.append({"role": "user", "content": user_message(s)})
        msgs.append({"role": "assistant", "content": demo_answer(s)})
    msgs.append({"role": "user", "content": user_message(row)})
    return msgs

print(build_messages(questions[0])[-1]["content"])
""")

code(r"""
# Model-size check (rule: <= 10B parameters for inference-only models) and environment info.
from huggingface_hub import HfApi
for m in MODELS:
    try:
        info = HfApi().model_info(m)
        print(m, "parameters:", f"{info.safetensors.total / 1e9:.2f}B" if info.safetensors else "n/a")
    except Exception as e:
        print(m, "model_info failed", e)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip list 2>/dev/null | grep -i -E "^(torch|transformers|vllm|triton) "
""")

md("## Generate candidates with each LLM (vLLM, tensor parallel over the two T4 GPUs)")
code(r"""
import torch
from vllm import LLM, SamplingParams

def generate_all(model_name, rows):
    think = model_name in THINKING_MODELS
    llm = LLM(model=model_name, dtype="half", tensor_parallel_size=torch.cuda.device_count(),
              max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92, seed=SEED, trust_remote_code=False,
              **LLM_KWARGS.get(model_name, {}))
    tok = llm.get_tokenizer()
    prompts = []
    for r in rows:
        prompts.append(tok.apply_chat_template(build_messages(r), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=think))
    t = time.time()
    if think:
        # reasoning mode: Qwen's recommended sampling for thinking (T=0.6, top_p=0.95, top_k=20), no greedy
        kw = {**dict(n=THINK_N, temperature=0.6, top_p=0.95, top_k=20), **THINK_SAMPLING.get(model_name, {})}
        sp = SamplingParams(**kw, max_tokens=THINK_MAX_TOKENS, seed=SEED)
        g_out, s_out = [], []
        longest = 0.0   # slowest chunk so far: do not start a chunk that would not finish inside the budget
        for c in range(0, len(prompts), CHUNK):   # chunked so a long run can stop early and keep its results
            if time.time() - T0 + 1.2 * longest > TIME_BUDGET:
                print("time budget reached after", c, "rows", flush=True)
                break
            tc = time.time()
            s_out += llm.generate(prompts[c:c + CHUNK], sp)
            longest = max(longest, time.time() - tc)
            g_out += [None] * (len(s_out) - len(g_out))
            json.dump({model_name: [[o.text for o in x.outputs] for x in s_out]}, open(OUTPUT_DIR / "raw_partial.json", "w"))
            print(model_name, "rows done", len(s_out), "elapsed", round(time.time() - t), flush=True)
    else:
        greedy = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, seed=SEED)
        sampled = SamplingParams(n=N_SAMPLES, temperature=TEMPERATURE, top_p=TOP_P,
                                 max_tokens=MAX_NEW_TOKENS, seed=SEED)
        g_out = llm.generate(prompts, greedy)
        s_out = llm.generate(prompts, sampled) if N_SAMPLES else [None] * len(rows)
    print(model_name, "thinking" if think else "", "generation secs", round(time.time() - t), flush=True)
    result = []
    for r, g, s in zip(rows[:len(s_out)], g_out, s_out):
        texts = ([g.outputs[0].text] if g is not None else []) + ([o.text for o in s.outputs] if s is not None else [])
        result.append(texts)
    del llm
    gc.collect(); torch.cuda.empty_cache()
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
        destroy_model_parallel(); destroy_distributed_environment()
    except Exception as e:
        print("cleanup:", e)
    return result

LLM_KWARGS = globals().get("LLM_KWARGS", {})
all_rows = (eval_rows if RUN_DEV else []) + (questions if RUN_TEST else [])
raw = {}   # model -> list of candidate texts per row
for m in MODELS:
    if SKIP_FAILED_MODELS:
        try:
            raw[m] = generate_all(m, all_rows)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("MODEL FAILED:", m, repr(e)[:500], flush=True)
            continue
    else:
        raw[m] = generate_all(m, all_rows)
    json.dump(raw, open(OUTPUT_DIR / "raw_generations.json", "w"))
MODELS = [m for m in MODELS if m in raw]
n_done = min(len(raw[m]) for m in MODELS) if MODELS else 0
all_rows = all_rows[:n_done]
if RUN_DEV and n_done < len(eval_rows):   # time budget cut the dev set short
    eval_rows = eval_rows[:n_done]
for m in MODELS:
    raw[m] = raw[m][:n_done]
if RUN_TEST:
    questions = all_rows[len(eval_rows) if RUN_DEV else 0:]
json.dump([r["task_id"] for r in all_rows], open(OUTPUT_DIR / "row_ids.json", "w"))
print("models used:", MODELS)
assert MODELS, "every model failed to load"
""")

md("## Execute all candidates in the sandbox and vote")
code(r"""
def candidates_for(i, row, models):
    cands = []
    for m in models:
        texts = raw[m][i]
        for j, t in enumerate(texts):
            w = 1.0 + (0.5 if j == 0 else 0.0)   # greedy answer gets a slightly larger vote
            cands.append((w, clean_code(t, row)))
    return cands

t = time.time()
executed = execute_candidates([(r, candidates_for(i, r, MODELS)) for i, r in enumerate(all_rows)], workers=8)
print("sandbox secs", round(time.time() - t))

from concurrent.futures import ThreadPoolExecutor
n_eval = len(eval_rows) if RUN_DEV else 0
per_model = {m: len(raw[m][0]) for m in MODELS} if all_rows else {}
if RUN_DEV:
    # does each (task, candidate) pass the hidden asserts? (dev/train only)
    keys = sorted({(i, src) for i in range(n_eval) for _, src, v in executed[i] if v is not None})
    with ThreadPoolExecutor(8) as pool:
        ok = dict(zip(keys, pool.map(lambda k: passes_asserts(k[1], eval_rows[k[0]]), keys)))

def subset(i, models):
    out, start = [], 0
    for m in MODELS:
        if m in models:
            out += executed[i][start:start + per_model[m]]
        start += per_model[m]
    return out

def report(models, k=None):
    # dev accuracy of greedy decoding, of execution-based voting, and the oracle (any candidate correct)
    g = v = o = 0
    for i in range(n_eval):
        ex = subset(i, models)
        if k is not None:  # keep greedy + first k samples of every model
            ex = [e for j, e in enumerate(ex) if j % (len(ex) // len(models)) <= k]
        g += ok.get((i, ex[0][1]), False)
        _, src, _ = vote(ex)
        v += ok.get((i, src), False)
        o += any(ok.get((i, s), False) for _, s, val in ex if val is not None)
    n = max(n_eval, 1)
    return {"greedy": round(g / n, 4), "vote": round(v / n, 4), "oracle": round(o / n, 4)}

if RUN_DEV:
    for m in MODELS:
        print(m, report([m]))
    if len(MODELS) > 1:
        print("ensemble", report(MODELS))
""")

md("## Write submission.csv")
code(r"""
if RUN_TEST:
    offset = len(eval_rows) if RUN_DEV else 0
    output_path = OUTPUT_DIR / "submission.csv"
    failed, low_conf = 0, 0
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("task_id", "outputs"))
        for k, row in enumerate(questions):
            values, src, conf = vote(executed[offset + k])
            failed += int(src is None)
            low_conf += int(conf < 0.5)
            writer.writerow((row["task_id"], json.dumps(values, ensure_ascii=True, allow_nan=False)))
    print(f"Wrote {len(questions)} rows; failed={failed}; low-confidence={low_conf}")
""")

if args.report:
    md(open(args.report).read())

nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(args.out, "w"), indent=1, ensure_ascii=False)
print("wrote", args.out, len(cells), "cells")
