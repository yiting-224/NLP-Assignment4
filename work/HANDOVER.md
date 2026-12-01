# Handover (cloud session -> local session)

## run1 v4 result (submitted 2026-12-01 17:00 UTC)
- Kaggle public score: **0.8750** (leaderboard rank 9 at submit time; 1st 0.945, 8th 0.895)
- Models (final inference system, 3 models, all <=10B, inference only):
  Qwen/Qwen3.5-9B (9.65B), Qwen/Qwen3-8B (8.19B), Qwen/Qwen2.5-Coder-7B-Instruct (7.62B)
- Dev (134 train+dev tasks, leave-one-out 4-shot TF-IDF ICL):

| model | greedy | vote | oracle |
|---|---|---|---|
| Qwen3.5-9B | 0.694 | 0.731 | 0.784 |
| Qwen3-8B | 0.634 | 0.657 | 0.694 |
| Coder-7B | 0.672 | 0.731 | 0.851 |
| ensemble | 0.694 | 0.761 | 0.888 |

- Test: 600 rows, 0 failed, 56 low-confidence.
- Runtime on Kaggle T4x2: 9B gen 4447s, 8B 2086s, Coder 1346s, sandbox 378s (~2h50m total).
- Settings: 1 greedy + 12 samples (T=0.8, top_p=0.95), greedy weight 1.5, enable_thinking=False,
  WASI sandbox (fuel 3e9, 10s, 512MB), execution-based majority vote.

## Files
- run1/run1.ipynb : the full submission notebook (self-contained, produces submission.csv)
- build_nb.py / core.py / vllm_fix.py : notebook generator + its cells
- build_exp.py, exp/ : report experiments (Q2 ICL vs LoRA-SFT on Coder-1.5B, Q3 decoding on Coder-7B)
  - hw4-exp v4 was still RUNNING on Kaggle at 17:00 UTC; fetch with
    `kaggle kernels output yiting224/hw4-exp -p exp_out` -> exp_results.json
- run1_out/ : submission.csv, raw_generations.json (all model outputs), log

## Ideas for further gains (oracle 0.888 vs vote 0.761 -> selection is the bottleneck)
- Qwen3-8B is the weakest; consider replacing it, or more samples for Coder-7B/9B.
- Better tie-breaking for low-confidence tasks (e.g. prefer candidates agreeing with the greedy of the best model).
- 4 submissions left today (5/day).
