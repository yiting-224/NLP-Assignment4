"""Combine run1 (non-thinking) with any number of thinking runs; grid-search weights on eval; optionally write a CSV.
usage: merge2.py RUN1_RAW THINK_RAW:IDS_JSON [...] [--write OUT.csv CONFIG_JSON]"""
import sys, json, csv, itertools
sys.path.insert(0, "/home/yiting/NLP-Assignment4/work")
from analyze import *
EC, OC = "/home/yiting/NLP-Assignment4/work/exec_cache.pkl", "/home/yiting/NLP-Assignment4/work/ok_cache.pkl"
args = sys.argv[1:]; write = None
if "--write" in args:
    k = args.index("--write"); write = (args[k + 1], json.loads(args[k + 2])); args = args[:k]
raw1, m1, rows1, n_eval = load(args[0]); ex1 = build(raw1, m1, rows1, EC); ok = oks(ex1, rows1, n_eval, OC)
byid = {r["task_id"]: r for r in eval_rows + test}
eval_ids = [r["task_id"] for r in eval_rows]
extra = {}   # (model) -> {task_id: [(src, values)]}
for spec in args[1:]:
    rp, ip = spec.split(":")
    raw = json.load(open(rp)); ids = json.load(open(ip))
    if isinstance(ids[0], str) and len(ids) != len(raw[list(raw)[0]]):   # run2: TEST_IDS file -> eval + template order
        s = set(ids); ids = eval_ids + [q["task_id"] for q in test if q["task_id"] in s]
    rows = [byid[t] for t in ids]
    for m in raw:
        raw[m] = raw[m][:len(rows)]
    ex = build(raw, list(raw), rows, EC); oks(ex, rows, sum(1 for t in ids if t in set(eval_ids)), OC)
    ok = oks(ex1, rows1, n_eval, OC)
    for m in raw:
        d = extra.setdefault(m + "#think", {})
        for t, cands in zip(ids, ex):
            d[t] = [(s, v) for mm, j, s, v in cands if mm == m]
tm = list(extra)
for m in tm:
    d = extra[m]; ev = [t for t in eval_ids if t in d]
    acc = sum(ok(eval_ids.index(t), s) for t in ev for s, v in d[t]) / max(1, sum(len(d[t]) for t in ev))
    vo = sum(ok(eval_ids.index(t), vote([(1, s, v) for s, v in d[t]])[1]) for t in ev) / max(1, len(ev))
    print(m, "eval rows", len(ev), "test rows", len(d) - len(ev), "per-sample", round(acc, 4), "vote", round(vo, 4))
def cands(i, cfg):
    w1, wt = cfg["w1"], cfg["wt"]; t = rows1[i]["task_id"]
    items = [(w1.get(m, 1.0) * (cfg.get("gw", 1.5) if j == 0 else 1.0), s, v) for m, j, s, v in ex1[i] if w1.get(m, 1.0) > 0]
    for m in tm:
        if t in extra[m] and wt.get(m, 0) > 0:
            items += [(wt[m], s, v) for s, v in extra[m][t]]
    return items
def acc(cfg): return sum(ok(i, vote(cands(i, cfg))[1]) for i in range(n_eval)) / n_eval
res = []
for d8 in (1.0, 0.0):
    for ws in itertools.product((0, 1, 2, 3, 5), repeat=len(tm)):
        cfg = {"w1": {"Qwen/Qwen3-8B": d8}, "wt": dict(zip(tm, ws))}
        res.append((acc(cfg), json.dumps(cfg)))
res.sort(key=lambda x: -x[0])
for a, c in res[:12]: print(round(a, 4), c)
if write:
    out, cfg = write; old = {r["task_id"]: r["outputs"] for r in csv.DictReader(open("/home/yiting/NLP-Assignment4/runs/run1v4/submission.csv"))}
    print("eval of chosen", round(acc(cfg), 4)); ch = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(("task_id", "outputs"))
        for k, r in enumerate(test):
            s = json.dumps(vote(cands(n_eval + k, cfg))[0], ensure_ascii=True, allow_nan=False); ch += s != old[r["task_id"]]; w.writerow((r["task_id"], s))
    print("wrote", out, "changed vs run1:", ch)
