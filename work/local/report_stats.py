"""Extra analyses for report Q4 (local CPU, cached sandbox results)."""
import sys, json, collections
sys.path.insert(0, "/home/yiting/NLP-Assignment4/work")
from analyze import *
EC, OC = "exec_cache.pkl", "ok_cache.pkl"
raw1, m1, rows1, n_eval = load("../runs/run1v4/raw_generations.json"); ex1 = build(raw1, m1, rows1, EC); ok = oks(ex1, rows1, n_eval, OC)
print("models", m1, "n_eval", n_eval)
def acc(models, k, gw=1.5):
    s = 0
    for i in range(n_eval):
        c = [((gw if j == 0 else 1.0), src, v) for m, j, src, v in ex1[i] if m in models and j <= k]
        s += ok(i, vote(c)[1])
    return round(s / n_eval, 4)
def oracle(models, k):
    return round(sum(any(ok(i, src) for m, j, src, v in ex1[i] if m in models and j <= k) for i in range(n_eval)) / n_eval, 4)
print("== samples per model (greedy + k sampled) -> vote acc / oracle")
for models in (["Qwen/Qwen3.5-9B"], ["Qwen/Qwen2.5-Coder-7B-Instruct"], ["Qwen/Qwen3.5-9B", "Qwen/Qwen2.5-Coder-7B-Instruct"], m1):
    print([m.split("/")[1] for m in models], [(k, acc(models, k), oracle(models, k)) for k in (0, 1, 2, 4, 8, 12)])
print("== confidence calibration (run1 ensemble, eval)")
bins = collections.defaultdict(lambda: [0, 0])
for i in range(n_eval):
    vals, src, conf = vote([((1.5 if j == 0 else 1.0), s, v) for m, j, s, v in ex1[i]])
    b = "<0.5" if conf < 0.5 else "0.5-0.8" if conf < 0.8 else "0.8-0.9" if conf < 0.9 else ">=0.9"
    bins[b][0] += ok(i, src); bins[b][1] += 1
for b in ("<0.5", "0.5-0.8", "0.8-0.9", ">=0.9"): print(b, bins[b], round(bins[b][0] / max(1, bins[b][1]), 3))
tb = collections.Counter()
for i in range(n_eval, len(rows1)):
    conf = vote([((1.5 if j == 0 else 1.0), s, v) for m, j, s, v in ex1[i]])[2]
    tb["<0.5" if conf < 0.5 else "0.5-0.8" if conf < 0.8 else "0.8-0.9" if conf < 0.9 else ">=0.9"] += 1
print("test conf dist", dict(tb))
print("== candidate execution failures (all inputs error/timeout), per model, eval+test")
for m in m1:
    c = [v for i in range(len(rows1)) for mm, j, s, v in ex1[i] if mm == m]
    print(m, len(c), "failed frac", round(sum(v is None for v in c) / len(c), 3))
