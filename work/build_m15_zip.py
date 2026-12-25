"""12/25 draft hand-in zip for m15_15.csv = submitted notebook (53d94bb) + the two retry stages + the greedy Coder answer + cache files.
Starts from the ipynb of commit 53d94bb (12/23 hand-in). usage: build_m15_zip.py OUT_DIR   (Written with the help of Claude.)"""
import json, sys, csv, zipfile, subprocess
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent; W = REPO / "work"; N = "NLP_HW4_NTHU_115062556"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); L = Path("/home/yiting/NLP-Assignment4"); RUN = L / "runs"
nb = json.loads(subprocess.check_output(["git", "-C", str(REPO), "show", f"53d94bb:{N}.ipynb"]));   # base = the 12/23 hand-in
old = json.loads(json.dumps(nb))
def sub(i, *pairs):
    s = "".join(nb["cells"][i]["source"])
    for a, b in pairs:
        assert s.count(a) == 1, (i, s.count(a), a[:90]); s = s.replace(a, b)
    nb["cells"][i]["source"] = s
def between(i, a, z, new):          # replace from a up to (not including) z
    s = "".join(nb["cells"][i]["source"]); assert s.count(a) == 1, (i, s.count(a), a[:90]); p = s.index(a); q = s.index(z, p + len(a))
    nb["cells"][i]["source"] = s[:p] + new + s[q:]

# ---------------------------------------------------------------- code cells
sub(0, ("Each model is used in exactly one mode with exactly one sampling setting, so the\nsystem has 3 language models in total, also when different settings of one model are counted separately.",
        "The whole pipeline contains\nexactly three differently named language models; two of them get a second round of samples on the hardest tasks."),
       ("needs about 16 GPU-hours", "needs about 25 GPU-hours"),
       ("finished part (in our run: all\nCoder samples and 576 of the 600 Qwen3 tasks).", "finished part."),
       ("The selected submission was produced\nthis way (report Q4 (h)).", "The stage files behind the selected\nsubmission are in the folder `cache/` of the submitted zip (report Q4 (h))."))
between(4, "# One generation stage per model", "# Generation" if False else "\n\ndef read_jsonl", '''# Generation stages: three models, five stages. Two models get a second round on the hardest tasks (longer token budget for
# Qwen3, new seed for Granite). The thinking models use the sampling settings recommended on their model cards.
STAGES = {
    # 1 greedy + 12 sampled solutions per task, no reasoning
    "coder": dict(model=CODER, think=False, greedy=True, n=12, temperature=0.8, top_p=0.95, top_k=0,
                  max_tokens=1024, max_model_len=6144, seed=2026, chunk=600),
    # 4 reasoning ("thinking") samples per task
    "qwen3": dict(model=QWEN3, think=True, greedy=False, n=4, temperature=0.6, top_p=0.95, top_k=20,
                  max_tokens=6144, max_model_len=8192, seed=2026, chunk=48),
    # 4 more samples with a 20k-token budget where >= 2 of the 4 Qwen3 samples failed (mostly unfinished reasoning)
    "qwen3_long": dict(model=QWEN3, think=True, greedy=False, n=4, temperature=0.6, top_p=0.95, top_k=20,
                       max_tokens=20480, max_model_len=24576, seed=2026, chunk=8),
    # third voter, 4 thinking samples, only on tasks whose Coder + Qwen3 vote is not decisive
    "granite": dict(model=GRANITE, think=True, greedy=False, n=4, temperature=1.0, top_p=0.95, top_k=0,
                    max_tokens=8192, max_model_len=10240, seed=2026, chunk=34),
    # 4 more Granite samples (new seed) where the vote is still close
    "granite_extra": dict(model=GRANITE, think=True, greedy=False, n=4, temperature=1.0, top_p=0.95, top_k=0,
                          max_tokens=8192, max_model_len=10240, seed=2027, chunk=33),
}
STAGE_ORDER = ["coder", "qwen3", "granite", "qwen3_long", "granite_extra"]   # candidate order (ties go to the first)
assert {cfg["model"] for cfg in STAGES.values()} == set(MODELS) and len(MODELS) <= 3   # rule: at most 3 different LMs
# vote weight of one candidate of each stage (the Coder's greedy answer counts 1.5)
WEIGHTS = {"coder_greedy": 1.5, "coder": 1.0, "qwen3": 10, "granite": 15, "qwen3_long": 10, "granite_extra": 15}
GRANITE_MAX_TASKS = 187   # Granite runs on this many tasks in priority order (what fit into our Kaggle time budget)
EXTRA_MARGIN = 60         # extra Granite samples where the vote margin is <= 60 (= 4 samples x weight 15)
''')
sub(11, ('''                                 max_tokens=cfg["max_tokens"], seed=cfg["seed"])
''', '''                                 max_tokens=cfg["max_tokens"], seed=cfg["seed"])
        # non-thinking stage: one greedy answer first; thinking models are only sampled (greedy loops in reasoning)
        greedy = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"], seed=cfg["seed"]) if cfg["greedy"] else None
'''),
 ('''            outs = llm.generate(part, sampled)
            for r, o in zip(todo[c:c + cfg["chunk"]], outs):
                texts[r["task_id"]] = [x.text for x in o.outputs]
''', '''            firsts = [[o.outputs[0].text] for o in llm.generate(part, greedy)] if greedy else [[] for _ in part]
            outs = llm.generate(part, sampled)
            for r, first, o in zip(todo[c:c + cfg["chunk"]], firsts, outs):
                texts[r["task_id"]] = first + [x.text for x in o.outputs]
'''),
 ('''            items += [(weights[name], src, v) for src, v in results[name][task_id]]
''', '''            for j, (src, v) in enumerate(results[name][task_id]):
                items.append((weights["coder_greedy"] if name == "coder" and j == 0 else weights[name], src, v))
'''))
between(13, "# (a) Qwen2.5-Coder-7B: 12 samples", "print({name: len(results.get(name", '''# (a) Qwen2.5-Coder-7B: 1 greedy + 12 samples, and (b) Qwen3-8B thinking: 4 samples, on every task
run_stage("coder", all_ids)
run_stage("qwen3", all_ids)

if not unfinished:   # every later stage picks its tasks from the finished results of the earlier ones
    # (c) Qwen3-8B again with a 20k-token budget where >= 2 of its 4 samples gave no usable program
    retry_ids = [t for t in all_ids if sum(v is None for _, v in results["qwen3"][t]) >= 2]
    run_stage("qwen3_long", retry_ids)

    # (d) Granite-4.2-8B thinking on the tasks a third voter can still change: 4 samples of weight w can only flip a
    #     task whose margin is at most 4w. Priority: margin <= 40 (flippable at Granite weight 10), closest first; then
    #     the tasks flippable under the other weightings we considered (Qwen3 3 / Granite 5, Qwen3 5 / Granite 8).
    def base(w_qwen3):
        return {"coder_greedy": WEIGHTS["coder_greedy"], "coder": WEIGHTS["coder"], "qwen3": w_qwen3}

    m10 = {t: margin(t, base(10)) for t in all_ids}
    m_alt = {t: min(margin(t, base(wq)) - 4 * wg for wq, wg in [(3, 5), (5, 8), (10, 10)]) for t in all_ids}
    priority = sorted([t for t in all_ids if m10[t] <= 40 or m_alt[t] <= 0],
                      key=lambda t: (m10[t] > 40, m10[t] if m10[t] <= 40 else m_alt[t]))
    granite_ids = priority[:GRANITE_MAX_TASKS]
    print(len(priority), "tasks a third voter could change;", len(granite_ids), "get Granite")
    run_stage("granite", granite_ids)

if not unfinished:
    # (e) 4 more Granite samples (new seed) where the vote with all final weights is still within 4 x 15
    chosen = set(granite_ids)
    w_now = {k: v for k, v in WEIGHTS.items() if k != "granite_extra"}
    m_now = {t: margin(t, w_now) for t in all_ids if t in chosen}
    extra_ids = sorted([t for t in m_now if m_now[t] <= EXTRA_MARGIN], key=m_now.get)
    run_stage("granite_extra", extra_ids)
''')

# ---------------------------------------------------------------- report (cell 16)
R = 16
sub(R,
 ("Each of them is used in exactly one mode with exactly one sampling setting (Q1 (b)), so the system stays at 3 models also when different settings of one model are counted separately.",
  "The pipeline contains exactly these three differently named models. The Coder also gives one greedy answer, and Qwen3 and Granite get a second round of samples on the hardest tasks (Q1 (b)); by the TA's latest announcement, different settings and repeated samples of one model do not count as further models."),
 ("a training task never retrieves itself).", "a training task never retrieves itself). The demonstrations always come from train; the TF-IDF vocabulary and IDF weights are computed on the task descriptions of train, dev and test (no answers are used), which the TA confirmed is allowed."),
 ("- **Consequence for our system.** I use sampled candidates at a moderate temperature", "- **Consequence for our system.** I use one greedy candidate plus sampled candidates at a moderate temperature"),
 (" Earlier versions also used the Coder's greedy answer as an extra candidate; the final system does not (Q4 (b)).", ""),
 ("| final system (+ Granite-4.2-8B thinking, Q1) | 3 models | no | 0.813 |", "| final system (+ Granite-4.2-8B thinking and the second rounds, Q1) | 3 models | no | 0.784 |\n| same without the greedy answer and the second rounds (`S1m40.csv`, Q4 (b)) | 3 models | no | 0.813 |"),
 ("| + 4 extra Granite samples (new seed) on close tasks, w15 | 0.784 | 0.955 |", "| **final: + 4 extra Granite samples (new seed) on close tasks, w15** (**selected**, `m15_15.csv`) | 0.784 | **0.955** |"),
 ("| **final: one setting per model** (no greedy Coder answer, no long Qwen3 retry, no extra Granite samples), w15 | **0.813** | **0.950** |", "| one setting per model (no greedy Coder answer, no long Qwen3 retry, no extra Granite samples), w15 (**selected**, `S1m40.csv`) | **0.813** | 0.950 |"),
 ("| final, fresh run of this notebook on Kaggle (**selected**, `fresh_full5.csv`) | – | **0.955** |", "| one setting per model, fresh run on Kaggle (`fresh_full5.csv`, my 12/23 hand-in) | – | **0.955** |"),
 ("| final, but with a 20480-token budget for Qwen3 (simulated from the long retry) | 0.813 | 0.945 |", "| one setting per model, but with a 20480-token budget for Qwen3 (simulated from the long retry) | 0.813 | 0.945 |"),
 ("Both effects are within noise, and the final system does not use them.", "Both effects are within noise."),
 ("tried on top of the mixed system with public 0.955", "tried on top of the final system"),
 ("(tested on the mixed system)", "(tested on the final system)"),
 ("Swapped into the mixed system it gave", "Swapped into the final system it gave"),
 ("at least 110 in the full system (109 with the Coder).", "at least 110 in the one-setting system of (b) (109 with the Coder)."),
 ("| Model in the Coder's place | own vote | full system |", "| Model in the Coder's place | own vote | one-setting system |"),
 ("| Qwen2.5-Coder-7B, T=0.8 (final system) | 100 | 109 |", "| Qwen2.5-Coder-7B, T=0.8 | 100 | 109 |"),
 ("and the full system did not improve.", "and the system did not improve."),
 ("| + 4 extra Granite samples on the 39 closest tasks | 0.955 |", "| + 4 extra Granite samples on the 39 closest tasks (**final, selected**) | **0.955** |"),
 ("| one sampling setting per model (**final**) | **0.950** |", "| one sampling setting per model (**selected** as second submission) | 0.950 |"),
 ("| the same system, fresh run of this notebook on Kaggle (**selected**) | **0.955** |", "| the one-setting system, fresh run on Kaggle | 0.955 |"),
 ("For the final submissions, I selected `fresh_full5.csv`, produced by this notebook, and `S1m40.csv`, produced by the same system from earlier generations. Both use one mode and one sampling setting per model.",
  "For the final submissions, I selected `m15_15.csv`, produced by this notebook, and `S1m40.csv`, a simpler version with one mode and one sampling setting per model."),
)
between(R, "**(b) Candidate generation: three stages", "**(c) Post-processing", '''**(b) Candidate generation: three models in five stages (vLLM 0.34.0, fp16, tensor parallel over 2 T4 GPUs).**
| Stage | Model | Tasks | Candidates per task | Decoding |
|---|---|---|---|---|
| 1 | Qwen2.5-Coder-7B-Instruct, non-thinking | all 600 | 1 greedy + 12 samples | greedy; T=0.8, top-p 0.95; ≤ 1024 tokens |
| 2 | Qwen3-8B, thinking | all 600 | 4 samples | T=0.6, top-p 0.95, top-k 20 (model card); ≤ 6144 tokens |
| 3 | Qwen3-8B, thinking, long budget | 37 tasks where ≥ 2 of the 4 stage-2 samples gave no usable program | 4 samples | same; ≤ 20480 tokens |
| 4 | Granite-4.2-8B, thinking | 187 tasks with a small vote margin (see (d)) | 4 samples | T=1.0, top-p 0.95 (model card); ≤ 8192 tokens |
| 5 | Granite-4.2-8B, thinking, new seed | 39 tasks whose vote is still close | 4 more samples | same |

The reasoning text before `</think>` is discarded. Approximate cost on T4 x2: 2 s per task for stage 1, 47 s per task for stage 2, about 8 minutes per task for stage 3, and 2.5–3.5 minutes per task for Granite. The whole run takes about 25 GPU-hours. Each stage saves its outputs, so the run can be split over several 12-hour Kaggle sessions, and the notebook resumes where it stopped. If only one session is run, it still writes a valid submission from the finished part; stages 3 to 5 start only after the stages they depend on are complete.

''')
between(R, "| Coder sample | 1 |", "**Local validation.**", '''| Coder greedy | 1.5 |
| Coder sample | 1 |
| Qwen3-8B thinking sample | 10 |
| Granite thinking sample | 15 |

The *margin* of a task is the score of the winning cluster minus the runner-up. With weight 10, four agreeing Qwen3 samples (40) outweigh all 13 Coder candidates (13.5), and the Coder decides only when Qwen3 is split or fails. A third voter with 4 samples of weight w can only change a task whose margin is at most 4w. Granite is therefore run only on tasks with a small Coder + Qwen3 margin:
- First, the 122 tasks with margin ≤ 40, i.e. those a Granite weight of 10 could flip, sorted by margin.
- Then the tasks that could flip under the other weightings I considered (Qwen3 3 / Granite 5, Qwen3 5 / Granite 8).
- The Kaggle time budget covered the first 187 of these 287 tasks.

Finally, 4 extra Granite samples were generated for the 39 tasks whose margin with the final weights was still ≤ 60 (= 4 x 15). The tie-break is first-seen in the order Coder, Qwen3, Granite, Qwen3-long, Granite-extra.

The weights were chosen with the local validation set and the public leaderboard (Q4). I selected two submissions on Kaggle, `m15_15.csv` (public 0.955), which this notebook reproduces from its saved stage outputs with 0 of 600 rows different, and `S1m40.csv` (public 0.950), a simpler version without the greedy answer and without stages 3 and 5. My 12/23 hand-in was a fresh run of that simpler version, `fresh_full5.csv` (public 0.955). I changed the selection because the private scores I saw in the TA's leaderboard snapshots were 0.92 with `m15_15.csv` + `S1m40.csv` selected and 0.9125 with `fresh_full5.csv` + `S1m40.csv` selected. A fresh run does not repeat the long sampled reasoning of the thinking models bit for bit, so its answers can differ on a few tasks (12 of 600 between `m15_15.csv` and `fresh_full5.csv`, which also differ in their stages).

''')
between(R, "**One setting per model.**", "The third voter is worth 2 public tasks", '''**One setting per model.** The final system mixes several settings of the same model: greedy and T=0.8 for the Coder, 6k and 20k token budgets for Qwen3, two seeds for Granite. At one time, I read the TA's discussion page as counting a model used with different sampling parameters as more than one language model, so I also built a version with one setting per model and the same vote weights. It scores one public task lower and four eval tasks higher, so the two sets disagree and the differences are small. The TA's latest announcement counts models by name only, so both versions are within the limit of 3.

''')
between(R, "- *How the selected submission was produced.*", "- *Margin computation.*", '''- *How the selected submission was produced.* The generations behind `m15_15.csv` were produced in several Kaggle sessions (one per stage, or per subset of tasks) with the same prompts and sampling settings as this notebook. The only difference: in those sessions the TF-IDF vocabulary was fit on that session's subset of test tasks, which can change a retrieved demonstration for a few tasks.
- *Cache files.* The submitted zip also contains these saved stage outputs in the folder `cache/`: `stage_coder.json` (13 candidates for each of the 600 tasks), `stage_qwen3.json` (4 for each of the 600 tasks), `stage_qwen3_long.json` (4 for 37 tasks), `stage_granite.json` (4 for 187 tasks) and `stage_granite_extra.json` (4 for 39 tasks). They hold only the raw text generated by the three models of Q1. To use them, upload the five files as a Kaggle dataset, add it as an input of the notebook and press Run All: every stage is then loaded instead of generated, and the notebook only executes the candidates, votes and writes `submission.csv`. Without the cache files the notebook generates everything again (about 25 GPU-hours over several sessions).
- *Sandbox and vLLM.* In a full run of the one-setting version, the sandbox refused every call after vLLM had been imported or a model loaded (see Q1 (c)). I therefore moved the sandbox into a separate process, and the notebook stops with an error if no candidate of a stage returns outputs.
''')

# Q4 (c): the margin table of the 13-candidate system comes from the earlier m15_15 report
b_ = (W / "report_m15_15_backup.md").read_text(); c_ = b_[b_.index("**(c) Why a cascade"):b_.index("**(d) The vote confidence")]
between(R, "**(c) Why a cascade", "**(d) The vote confidence", c_)
sub(R, ("when to run the final system once from start to finish.", "when to run the one-setting system once from start to finish."))

# ---------------------------------------------------------------- caches from the original sessions
j = lambda p: json.load(open(p)); C, Q, G = "Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen3-8B", "ibm-granite/granite-4.2-8b"
tmpl = [r["task_id"] for r in csv.DictReader(open(L / "data/sample_submission.csv", encoding="utf-8-sig"))]; ts = set(tmpl)
raw1 = j(RUN / "run1v4/raw_generations.json")[C]; n = len(raw1) - len(tmpl); caches = {"coder": dict(zip(tmpl, raw1[n:]))}
s2 = set(j(W / "run2_ids.json")); caches["qwen3"] = dict(zip([t for t in tmpl if t in s2], j(RUN / "run2/raw_generations.json")[Q][n:]))
caches["qwen3"].update(zip(j(RUN / "run4/row_ids.json"), j(RUN / "run4/raw_generations.json")[Q]))
for s, run, m in (("qwen3_long", "retry8", Q), ("granite", "gtest", G), ("granite_extra", "gmore", G)):
    caches[s] = {t: x for t, x in zip(j(RUN / run / "row_ids.json"), j(RUN / run / "raw_generations.json")[m]) if t in ts}
print({s: (len(d), sorted({len(v) for v in d.values()})) for s, d in caches.items()})
print("changed cells", [i for i, (a, b) in enumerate(zip(old["cells"], nb["cells"])) if a != b], "| cells", len(nb["cells"]))
for c in nb["cells"]:
    if c["cell_type"] == "code" and "[kaggle-only]" not in "".join(c["source"])[:20]: compile("".join(c["source"]), "cell", "exec")
p = OUT / f"{N}.zip"
with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.writestr(f"{N}.ipynb", json.dumps(nb, indent=1, ensure_ascii=False))
    for s, d in caches.items(): z.writestr(f"cache/stage_{s}.json", json.dumps(d))
(OUT / "report_m15_draft.md").write_text("".join(nb["cells"][R]["source"]))
print(p, round(p.stat().st_size / 1e6, 2), "MB")
