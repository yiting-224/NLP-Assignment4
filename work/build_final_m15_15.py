"""Build the final HW4 notebook NLP_HW4_NTHU_115062556.ipynb (code + report).

The notebook is the complete code of the selected submission (public 0.955, subs/m15_15.csv):
Coder-7B (non-thinking)  ->  Qwen3-8B thinking  ->  Qwen3-8B long retry  ->  Granite-4.2-8B thinking on the
low-margin tasks  ->  4 extra Granite samples where the vote is still close  ->  weighted execution vote.
Every generation stage saves its outputs, so the ~25 GPU-hours can be spread over several Kaggle sessions.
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
output vectors produces `submission.csv`.

How to run: open this notebook from the HW4 competition Code tab, choose **GPU T4 x2**, turn **Internet on** (the weights are
downloaded from Hugging Face) and **Save & Run All**. The whole pipeline needs about 25 GPU-hours, more than one 12-hour
Kaggle session. Every generation stage saves its outputs to `/kaggle/working/stage_<name>.json` and stops cleanly when the
time budget is reached; then add that version's output as an input of the notebook (*Add Input → Your Work*) and run it
again. Finished stages are loaded instead of regenerated, and the notebook continues where it stopped.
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

# Generation stages. Thinking stages use the sampling settings recommended on each model card.
STAGES = {
    # 1 greedy + 12 sampled solutions per task, no reasoning
    "coder": dict(model=CODER, think=False, n=12, temperature=0.8, top_p=0.95, top_k=0,
                  max_tokens=1024, max_model_len=6144, seed=2026, chunk=600),
    # 4 reasoning ("thinking") samples per task
    "qwen3": dict(model=QWEN3, think=True, n=4, temperature=0.6, top_p=0.95, top_k=20,
                  max_tokens=6144, max_model_len=8192, seed=2026, chunk=48),
    # retry with a 20k-token budget where >= 2 of the 4 Qwen3 samples failed (mostly unfinished reasoning)
    "qwen3_long": dict(model=QWEN3, think=True, n=4, temperature=0.6, top_p=0.95, top_k=20,
                       max_tokens=20480, max_model_len=24576, seed=2026, chunk=37),
    # third voter, only on the tasks whose Coder + Qwen3 vote is not decisive
    "granite": dict(model=GRANITE, think=True, n=4, temperature=1.0, top_p=0.95, top_k=0,
                    max_tokens=8192, max_model_len=10240, seed=2026, chunk=34),
    # 4 more Granite samples (new seed) where the vote is still close
    "granite_extra": dict(model=GRANITE, think=True, n=4, temperature=1.0, top_p=0.95, top_k=0,
                          max_tokens=8192, max_model_len=10240, seed=2027, chunk=33),
}
STAGE_ORDER = ["coder", "qwen3", "granite", "qwen3_long", "granite_extra"]   # candidate order (ties go to the first)
# vote weight of one candidate of each stage (the Coder's greedy answer counts 1.5)
WEIGHTS = {"coder_greedy": 1.5, "coder": 1.0, "qwen3": 10, "granite": 15, "qwen3_long": 10, "granite_extra": 15}
GRANITE_MAX_TASKS = 187   # Granite runs on this many tasks in priority order (what fit into our Kaggle time budget)
EXTRA_MARGIN = 60         # extra Granite samples where the vote margin is <= 60 (= 4 samples x weight 15)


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
class OutOfTime(RuntimeError):
    pass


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
    if todo:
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
        # non-thinking stage: one greedy answer first; thinking models are only sampled (greedy loops in reasoning)
        greedy = None if cfg["think"] else SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"], seed=cfg["seed"])
        longest, t = 0.0, time.time()
        for c in range(0, len(todo), cfg["chunk"]):   # chunked so a long stage can stop early and keep its results
            if time.time() - T0 + 1.2 * longest > TIME_BUDGET:
                print("time budget reached", flush=True)
                break
            tc = time.time()
            part = prompts[c:c + cfg["chunk"]]
            g_out = llm.generate(part, greedy) if greedy else [None] * len(part)
            s_out = llm.generate(part, sampled)
            for r, g, s in zip(todo[c:c + cfg["chunk"]], g_out, s_out):
                texts[r["task_id"]] = ([g.outputs[0].text] if g is not None else []) + [o.text for o in s.outputs]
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
    missing = [r["task_id"] for r in rows if r["task_id"] not in texts]
    if missing:
        raise OutOfTime(f"stage {name}: {len(missing)} tasks left. Add this version's output as an input of the "
                        "notebook and run it again; finished work is loaded and generation continues.")
    stage_path(name).write_text(json.dumps(texts))
    return {r["task_id"]: texts[r["task_id"]] for r in rows}


results = {}   # stage -> {task_id: [(source, output vector or None), ...]}


def run_stage(name, ids):
    rows = [by_id[t] for t in ids]
    texts = generate_stage(name, rows)
    t = time.time()
    executed = execute_candidates([(r, [(0, clean_code(x, r)) for x in texts[r["task_id"]]]) for r in rows], workers=8)
    results[name] = {r["task_id"]: [(src, v) for _, src, v in ex] for r, ex in zip(rows, executed)}
    print(f"stage {name}: executed in {time.time() - t:.0f}s", flush=True)


def candidates(task_id, weights):
    # (weight, source, outputs) of every candidate of the stages with a positive weight, in STAGE_ORDER
    items = []
    for name in STAGE_ORDER:
        if weights.get(name, 0) > 0 and task_id in results.get(name, {}):
            for j, (src, v) in enumerate(results[name][task_id]):
                w = weights["coder_greedy"] if name == "coder" and j == 0 else weights[name]
                items.append((w, src, v))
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

# (a) Qwen2.5-Coder-7B: 1 greedy + 12 samples, and (b) Qwen3-8B thinking: 4 samples, on every task
run_stage("coder", all_ids)
run_stage("qwen3", all_ids)

# (c) Qwen3-8B again with a 20k-token budget where >= 2 of its 4 samples gave no usable program
retry_ids = [t for t in all_ids if sum(v is None for _, v in results["qwen3"][t]) >= 2]
run_stage("qwen3_long", retry_ids)

# (d) Granite-4.2-8B thinking on the tasks a third voter can still change. With Qwen3 at weight 10 (4 samples = 40),
#     Granite can only flip a task whose Coder + Qwen3 margin is at most 4 x its weight. Priority: margin <= 40
#     (flippable at Granite weight 10), sorted by margin; then the tasks flippable under the other weightings we
#     considered (Qwen3 3 / Granite 5, Qwen3 5 / Granite 8). Our time budget allowed the first GRANITE_MAX_TASKS.
def base(w_qwen3):
    return {"coder_greedy": WEIGHTS["coder_greedy"], "coder": WEIGHTS["coder"], "qwen3": w_qwen3}

m10 = {t: margin(t, base(10)) for t in all_ids}
m_alt = {t: min(margin(t, base(wq)) - 4 * wg for wq, wg in [(3, 5), (5, 8), (10, 10)]) for t in all_ids}
priority = sorted([t for t in all_ids if m10[t] <= 40 or m_alt[t] <= 0],
                  key=lambda t: (m10[t] > 40, m10[t] if m10[t] <= 40 else m_alt[t]))
granite_ids = priority[:GRANITE_MAX_TASKS]
print(len(priority), "tasks a third voter could change;", len(granite_ids), "get Granite")
run_stage("granite", granite_ids)

# (e) 4 more Granite samples (new seed) where the vote with all final weights is still within 4 x 15
chosen = set(granite_ids)
w_now = {k: v for k, v in WEIGHTS.items() if k != "granite_extra"}
m_now = {t: margin(t, w_now) for t in all_ids if t in chosen}
extra_ids = sorted([t for t in m_now if m_now[t] <= EXTRA_MARGIN], key=m_now.get)
run_stage("granite_extra", extra_ids)
print({name: len(results[name]) for name in STAGE_ORDER}, "tasks per stage; elapsed", round(time.time() - T0), "s")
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
