"""Build the final HW4 notebook NLP_HW4_NTHU_115062556.ipynb (code + report).

The notebook is the complete code of the selected submission (public 0.950, subs/S1m40.csv):
Coder-7B (non-thinking)  ->  Qwen3-8B thinking  ->  Granite-4.2-8B thinking on the low-margin tasks  ->  weighted
execution vote. TA FAQ (12/19): one model used with different sampling parameters or thinking modes counts as several
models, so each of the 3 models has exactly one mode and one sampling setting. (build_final_m15_15.py = old version.)
Every generation stage saves its outputs, so the ~16 GPU-hours can be spread over several Kaggle sessions.
usage: python build_final.py [OUT.ipynb] [REPORT.md]
(Written with the help of Claude, a generative AI assistant.)"""
import json, sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "NLP_HW4_NTHU_115062556.ipynb"
REPORT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "report.md"
GENAI = "# (Written with the help of Claude (Anthropic), a generative AI coding assistant, under my direction; see report Q5.)"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md("""
# Code Generation

Final system of HW4: three open-weight LLMs (all ≤ 10B, inference only, in-context learning, no gradient computation)
generate Python solutions, every solution is executed in the WASI sandbox of the sample code, and a weighted vote over the
output vectors produces `submission.csv`. Each model is used in exactly one mode with exactly one sampling setting, so the
system has 3 language models in total, also when different settings of one model are counted separately.

How to run: open this notebook from the HW4 competition Code tab, choose **GPU T4 x2**, turn **Internet on** (the weights are
downloaded from Hugging Face) and **Save & Run All**. The whole pipeline needs about 16 GPU-hours, more than one 12-hour
Kaggle session. Every generation stage saves its outputs to `/kaggle/working/stage_<name>.json` and stops cleanly when the
time budget is reached. A single session already writes a valid `submission.csv` from the finished part (in our run: all
Coder samples and 576 of the 600 Qwen3 tasks). To complete it, add that version's output as an input of the notebook
(*Add Input → Your Work*; or upload the `stage_*.json` files as a private dataset and add that) and run it again: finished
work is loaded instead of regenerated, and the notebook continues where it stopped. The selected submission was produced
this way (report Q4 (h)).
""")

code(r"""
# [kaggle-only] Install the inference engine (vLLM) and the WASI sandbox that the sample code uses.
""" + GENAI + r"""
!pip uninstall -q -y torchao
!pip install -q vllm==0.34.0 nvidia-cutlass-dsl
!pip install -q wasi-python==0.1.6 wasmtime==51.0.0
""")

code("# [kaggle-only]\n" + GENAI + "\n" + (HERE / "vllm_fix.py").read_text())


md("## 1. Load the competition data")
code(r"""
""" + GENAI + r"""
import csv, json, os, re, time, gc, warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)   # from ast-parsing model-written code
T0 = time.time()
KAGGLE_INPUT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")
COMPETITION_SLUG = "nthu-nlp-2026-assignment-4-code-generation"
DATA_DIR = KAGGLE_INPUT / "competitions" / COMPETITION_SLUG
if not DATA_DIR.is_dir():
    DATA_DIR = KAGGLE_INPUT / COMPETITION_SLUG

# ---- the three language models of the system (inference only, in-context learning, all <= 10B parameters) ----
CODER = "Qwen/Qwen2.5-Coder-7B-Instruct"
QWEN3 = "Qwen/Qwen3-8B"
GRANITE = "ibm-granite/granite-4.2-8b"
MODELS = [CODER, QWEN3, GRANITE]

N_SHOTS = 4               # retrieved demonstrations per prompt
TIME_BUDGET = 11 * 3600   # seconds: no new generation chunk starts after this (a Kaggle session ends at 12 h)

# One generation stage per model = one mode and one sampling setting per model (3 in total; no greedy + sampled mix, no
# second token budget, no second seed). The thinking models use the sampling settings recommended on their model cards.
STAGES = {
    # 12 sampled solutions per task, no reasoning
    "coder": dict(model=CODER, think=False, n=12, temperature=0.8, top_p=0.95, top_k=0,
                  max_tokens=1024, max_model_len=6144, seed=2026, chunk=600),
    # 4 reasoning ("thinking") samples per task
    "qwen3": dict(model=QWEN3, think=True, n=4, temperature=0.6, top_p=0.95, top_k=20,
                  max_tokens=6144, max_model_len=8192, seed=2026, chunk=48),
    # third voter, 4 thinking samples, only on the tasks whose Coder + Qwen3 vote is not decisive
    "granite": dict(model=GRANITE, think=True, n=4, temperature=1.0, top_p=0.95, top_k=0,
                    max_tokens=8192, max_model_len=10240, seed=2026, chunk=34),
}
STAGE_ORDER = ["coder", "qwen3", "granite"]   # candidate order (ties go to the first)
assert len(STAGES) == len({cfg["model"] for cfg in STAGES.values()}) == len(MODELS) <= 3   # rule: at most 3 LMs
WEIGHTS = {"coder": 1.0, "qwen3": 10, "granite": 15}   # vote weight of one candidate of each stage
GRANITE_MARGIN = 40   # Granite runs where the Coder + Qwen3 margin is at most 4 Qwen3 samples x weight 10


def read_jsonl(name):
    with (DATA_DIR / name).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


questions = read_jsonl("test.jsonl")
train_rows = read_jsonl("train.jsonl")
dev_rows = read_jsonl("dev.jsonl")
with (DATA_DIR / "sample_submission.csv").open(encoding="utf-8-sig", newline="") as f:
    template = list(csv.DictReader(f))
by_id = {row["task_id"]: row for row in questions}
questions = [by_id[row["task_id"]] for row in template]   # submission order
print(len(questions), "test tasks,", len(train_rows), "train,", len(dev_rows), "dev")
""")

md("## 2. Run each answer on the test inputs (sandbox), group equal outputs and vote")
code(GENAI + "\n" + (HERE / "core.py").read_text())

md("## 3. In-context-learning prompts: retrieved demonstrations + the concrete call arguments")
code(r"""
""" + GENAI + r"""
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
    picks = []
    for i in sims.argsort()[::-1]:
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
# [kaggle-only] Model-size check (rule: <= 10B parameters for inference-only models) and environment info.
""" + GENAI + r"""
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

md("## 4. Load the models and generate candidates (vLLM, tensor parallel over the two T4 GPUs)")
code(r"""
""" + GENAI + r"""
unfinished = {}   # stage -> number of tasks left when the time budget was reached


def stage_path(name):
    return OUTPUT_DIR / f"stage_{name}.json"


def load_stage(name):
    # {task_id: [generated texts]} from earlier sessions (attached notebook outputs) and from this session
    texts = {}
    for p in sorted(KAGGLE_INPUT.glob(f"**/stage_{name}.json")) + [stage_path(name)]:
        if p.is_file():
            texts.update(json.loads(p.read_text()))
    return texts


def generate_stage(name, rows):
    cfg = STAGES[name]
    texts = load_stage(name)
    todo = [r for r in rows if r["task_id"] not in texts]
    print(f"stage {name}: {len(rows)} tasks, {len(rows) - len(todo)} loaded, {len(todo)} to generate", flush=True)
    if todo and time.time() - T0 < TIME_BUDGET:
        import torch
        from vllm import LLM, SamplingParams
        llm = LLM(model=cfg["model"], dtype="half", tensor_parallel_size=torch.cuda.device_count(),
                  max_model_len=cfg["max_model_len"], gpu_memory_utilization=0.92, seed=cfg["seed"],
                  trust_remote_code=False)
        tok = llm.get_tokenizer()
        prompts = [tok.apply_chat_template(build_messages(r), tokenize=False, add_generation_prompt=True,
                                           enable_thinking=cfg["think"]) for r in todo]
        sampled = SamplingParams(n=cfg["n"], temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                                 max_tokens=cfg["max_tokens"], seed=cfg["seed"])
        longest, t = 0.0, time.time()
        for c in range(0, len(todo), cfg["chunk"]):   # chunked so a long stage can stop early and keep its results
            if time.time() - T0 + 1.2 * longest > TIME_BUDGET:
                print("time budget reached", flush=True)
                break
            tc = time.time()
            part = prompts[c:c + cfg["chunk"]]
            outs = llm.generate(part, sampled)
            for r, o in zip(todo[c:c + cfg["chunk"]], outs):
                texts[r["task_id"]] = [x.text for x in o.outputs]
            stage_path(name).write_text(json.dumps(texts))
            longest = max(longest, time.time() - tc)
            print(name, "tasks done", c + len(part), "/", len(todo), "secs", round(time.time() - t), flush=True)
        del llm
        gc.collect(); torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
            destroy_model_parallel(); destroy_distributed_environment()
        except Exception as e:
            print("cleanup:", e)
    stage_path(name).write_text(json.dumps(texts))
    missing = sum(r["task_id"] not in texts for r in rows)
    if missing:
        unfinished[name] = missing
        print(f"stage {name}: {missing} tasks left for the next session", flush=True)
    return {r["task_id"]: texts[r["task_id"]] for r in rows if r["task_id"] in texts}


results = {}   # stage -> {task_id: [(source, output vector or None), ...]}


def run_stage(name, ids):
    rows = [by_id[t] for t in ids]
    texts = generate_stage(name, rows)
    rows = [r for r in rows if r["task_id"] in texts]   # all of them, unless the time budget was reached
    t = time.time()
    executed = execute_candidates([(r, [(0, clean_code(x, r)) for x in texts[r["task_id"]]]) for r in rows], workers=8)
    results[name] = {r["task_id"]: [(src, v) for _, src, v in ex] for r, ex in zip(rows, executed)}
    ran = sum(v is not None for ex in executed for _, _, v in ex)
    total = sum(len(ex) for ex in executed)
    print(f"stage {name}: executed in {time.time() - t:.0f}s; {ran} / {total} candidates returned outputs", flush=True)
    if total and not ran:   # the sandbox refuses every call (it never happens to real candidates): stop, do not vote
        raise RuntimeError(f"stage {name}: no candidate ran in the sandbox")


def candidates(task_id, weights):
    # (weight, source, outputs) of every candidate of the stages with a positive weight, in STAGE_ORDER
    items = []
    for name in STAGE_ORDER:
        if weights.get(name, 0) > 0 and task_id in results.get(name, {}):
            items += [(weights[name], src, v) for src, v in results[name][task_id]]
    return items


def margin(task_id, weights):
    # weight of the winning output cluster minus the runner-up (how many votes a new voter needs to flip it)
    score = {}
    for w, _, v in candidates(task_id, weights):
        if v is not None:
            k = canonical(v)
            score[k] = score.get(k, 0) + w
    top = sorted(score.values(), reverse=True) + [0, 0]
    return top[0] - top[1]
""")

md("## 5. Cascade: cheap candidates for every task, expensive reasoning only where the vote is not decisive")
code(r"""
""" + GENAI + r"""
all_ids = [q["task_id"] for q in questions]

# (a) Qwen2.5-Coder-7B: 12 samples, and (b) Qwen3-8B thinking: 4 samples, on every task
run_stage("coder", all_ids)
run_stage("qwen3", all_ids)

# (c) Granite-4.2-8B thinking: 4 samples where the Coder + Qwen3 vote is not decisive (Qwen3 split or failing),
#     closest votes first
first_two = {"coder": WEIGHTS["coder"], "qwen3": WEIGHTS["qwen3"]}
m = {t: margin(t, first_two) for t in all_ids}
granite_ids = sorted([t for t in all_ids if m[t] <= GRANITE_MARGIN], key=m.get)
print(len(granite_ids), "tasks with margin <=", GRANITE_MARGIN, "get Granite")
if not unfinished:   # the margins are only final when the first two stages are complete
    run_stage("granite", granite_ids)
print({name: len(results.get(name, {})) for name in STAGE_ORDER}, "tasks per stage; elapsed", round(time.time() - T0), "s")
""")

md("## 6. Write submission.csv")
code(r"""
""" + GENAI + r"""
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "submission.csv"
failed, low_conf = 0, 0
with output_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("task_id", "outputs"))
    for q in questions:
        values, src, conf = vote(candidates(q["task_id"], WEIGHTS))
        failed += int(src is None)
        low_conf += int(conf < 0.5)
        writer.writerow((q["task_id"], json.dumps(values, ensure_ascii=True, allow_nan=False)))
print(f"Wrote {len(questions)} rows to {output_path}; failed={failed}; low-confidence={low_conf}")
if unfinished:
    print("TIME BUDGET REACHED, tasks left per stage:", unfinished, "- the submission above uses the finished part only. Add this",
          "version's output as an input of the notebook and run it again to complete it.")
else:
    print("All stages complete.")
""")

md(REPORT.read_text())

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", OUT, len(cells), "cells")
