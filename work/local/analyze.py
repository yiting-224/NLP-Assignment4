"""Local analysis of Kaggle generations: execute candidates in the WASI sandbox, vote, score eval rows.
Usage: python analyze.py RAW_JSON [models...]"""
import sys, json, ast, csv, pickle, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from helpers import *  # clean_code, execute_candidates, vote, inputs_from_asserts, passes_asserts

D = Path(__file__).parent.parent / "data"
def rj(n): return [json.loads(l) for l in open(D/n, encoding="utf-8-sig") if l.strip()]
train, dev, test = rj("train.jsonl"), rj("dev.jsonl"), rj("test.jsonl")
tmpl = list(csv.DictReader(open(D/"sample_submission.csv", encoding="utf-8-sig")))
by = {r["task_id"]: r for r in test}; test = [by[r["task_id"]] for r in tmpl]
eval_rows = []
for r in train + dev:
    r = dict(r); r["inputs"] = inputs_from_asserts(r)
    if r["inputs"]: eval_rows.append(r)

def load(raw_path):
    raw = json.load(open(raw_path))
    models = list(raw)
    n_eval = len(eval_rows)
    rows = eval_rows + test
    assert all(len(raw[m]) == len(rows) for m in models), {m: len(raw[m]) for m in models}
    return raw, models, rows, n_eval

def build(raw, models, rows, cache_path):
    """Execute every distinct candidate once (cached). Returns ex[i] = list of (model, j, src, values)."""
    cache = pickle.load(open(cache_path, "rb")) if os.path.exists(cache_path) else {}
    tasks, meta = [], []
    for i, r in enumerate(rows):
        cands = []
        for m in models:
            for j, t in enumerate(raw[m][i]):
                cands.append((m, j, clean_code(t, r)))
        meta.append(cands)
    todo = {(rows[i]["task_id"], src): (src, rows[i]["entry_point"], rows[i]["inputs"])
            for i, cands in enumerate(meta) for _, _, src in cands if (rows[i]["task_id"], src) not in cache}
    print("to execute:", len(todo), flush=True)
    keys = list(todo)
    with ThreadPoolExecutor(12) as pool:
        for k, v in zip(keys, pool.map(lambda k: collect_outputs(*todo[k]), keys)):
            cache[k] = v
    pickle.dump(cache, open(cache_path, "wb"))
    return [[(m, j, src, cache[(rows[i]["task_id"], src)]) for m, j, src in cands] for i, cands in enumerate(meta)]

def oks(ex, rows, n_eval, cache_path):
    cache = pickle.load(open(cache_path, "rb")) if os.path.exists(cache_path) else {}
    keys = sorted({(i, src) for i in range(n_eval) for _, _, src, v in ex[i] if v is not None and (rows[i]["task_id"], src) not in cache})
    with ThreadPoolExecutor(12) as pool:
        for (i, src), ok in zip(keys, pool.map(lambda k: passes_asserts(k[1], rows[k[0]]), keys)):
            cache[(rows[i]["task_id"], src)] = ok
    pickle.dump(cache, open(cache_path, "wb"))
    return lambda i, src: bool(src) and cache.get((rows[i]["task_id"], src), False)
