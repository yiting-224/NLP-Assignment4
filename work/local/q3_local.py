"""Report Q3 (decoding strategies) on the local RTX 3050 (4 GB): Qwen2.5-Coder-1.5B-Instruct, 4-shot ICL prompt,
134 train+dev tasks. Beam widths 1/2/4/8 and sampling temperatures with n=8 (Hugging Face transformers).
Results are appended to runs/exp/q3_local.json after each configuration; already-finished configs are skipped.
(Written with the help of Claude, a generative AI assistant; see report Q5.)
usage: python -I q3_local.py [LIMIT]"""
import json, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from helpers import *  # noqa: F401,F403  (sandbox, clean_code, vote, passes_asserts, inputs_from_asserts)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = HERE.parent
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = ROOT / "runs/exp" / ("q3_local.json" if not LIMIT else "q3_local_smoke.json")
RAW = OUT.with_suffix(".raw.jsonl")
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_NEW_TOKENS, N_SHOTS, SEED = 1024, 4, 2026

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8-sig") if l.strip()]
train_rows, dev_rows = read_jsonl(ROOT / "data/train.jsonl"), read_jsonl(ROOT / "data/dev.jsonl")
questions = read_jsonl(ROOT / "data/test.jsonl")
eval_rows = []
for r in train_rows + dev_rows:
    r = dict(r); r["inputs"] = inputs_from_asserts(r)
    if r["inputs"]:
        eval_rows.append(r)
if LIMIT:
    eval_rows = eval_rows[:LIMIT]
print("eval tasks", len(eval_rows))

# same prompt construction as the submission notebook (cell 5 of run1.ipynb)
nb = json.load(open(Path.home() / "claude-test/NLP-Assignment4/work/run1/run1.ipynb"))
cell = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"][5]
cell = cell if isinstance(cell, str) else "".join(cell)
exec(cell.rsplit("print(build_messages", 1)[0], globals())

def pass_rates(rows, texts_per_row):
    keys = sorted({(i, clean_code(t, r)) for i, (r, texts) in enumerate(zip(rows, texts_per_row)) for t in texts})
    with ThreadPoolExecutor(8) as pool:
        ok = dict(zip(keys, pool.map(lambda k: passes_asserts(k[1], rows[k[0]]), keys)))
    p1 = statistics.mean(statistics.mean(ok[(i, clean_code(t, r))] for t in texts)
                         for i, (r, texts) in enumerate(zip(rows, texts_per_row)))
    tasks = [(r, [(1.0, clean_code(t, r)) for t in texts]) for r, texts in zip(rows, texts_per_row)]
    ex = execute_candidates(tasks)
    vacc = statistics.mean(ok.get((i, vote(e)[1]), False) for i, e in enumerate(ex))
    anyok = statistics.mean(any(ok[(i, clean_code(t, r))] for t in texts)
                            for i, (r, texts) in enumerate(zip(rows, texts_per_row)))
    return {"pass@1": round(p1, 4), "vote_acc": round(vacc, 4), "pass@n": round(anyok, 4)}

results = json.load(open(OUT)) if OUT.exists() else {}
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
prompts = [tok.apply_chat_template(build_messages(r), tokenize=False, add_generation_prompt=True) for r in eval_rows]

configs = [("beam1 (greedy)", dict(num_beams=1, do_sample=False), 4),
           ("beam2", dict(num_beams=2, do_sample=False, early_stopping=True), 2),
           ("beam4", dict(num_beams=4, do_sample=False, early_stopping=True), 1),
           ("beam8", dict(num_beams=8, do_sample=False, early_stopping=True), 1)]
configs += [(f"T={t} n=8", dict(do_sample=True, temperature=t, top_p=0.95, num_return_sequences=8), 1)
            for t in (0.2, 0.6, 1.0, 1.4)]

for name, kw, bs in configs:
    if name in results:
        print("skip", name, results[name]); continue
    torch.manual_seed(SEED)
    k = kw.get("num_return_sequences", 1)
    t0, texts = time.time(), []
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id, **kw)
        dec = [tok.decode(g[enc.input_ids.shape[1]:], skip_special_tokens=True) for g in gen]
        texts += [dec[j:j + k] for j in range(0, len(dec), k)]
        if s % 20 == 0:
            print(name, s, round(time.time() - t0), flush=True)
    secs = round(time.time() - t0)
    res = pass_rates(eval_rows, texts); res["secs"] = secs
    res["mean_chars"] = round(statistics.mean(len(t) for ts in texts for t in ts))
    results[name] = res
    print(name, res, flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
    with open(RAW, "a") as f:
        f.write(json.dumps({"config": name, "texts": texts}) + "\n")
print(json.dumps(results, indent=1))
