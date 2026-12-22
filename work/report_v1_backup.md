# Report

Your Kaggle username: 17568160

Your public leaderboard score: 0.905 (to be updated with the final selected submission)

Your private leaderboard score: (available after the competition closes on 12/23)

1. (10%) Please describe the details of your implementation for the code generation system. (Please list all the models you use)

Language Model List: 
- `Qwen/Qwen3.5-9B` (inference only, in-context learning; used both in non-thinking and in thinking mode)
- `Qwen/Qwen3-8B` (inference only, in-context learning; used in thinking mode)
- `Qwen/Qwen2.5-Coder-7B-Instruct` (inference only, in-context learning)

All three are open-weight models downloaded from Hugging Face and run locally on Kaggle (2 x T4) with vLLM; no gradient computation, every model is below 10B parameters, and no external API or external training data is used. `Qwen/Qwen2.5-Coder-1.5B-Instruct` was used only in the separate report experiments (Q2/Q3, including LoRA SFT with a model below 2B) and is not part of the submission system.

Answer:

The system is "sample many programs, run them, and let the outputs vote" (execution-based self-consistency). It has four stages.

**(a) Prompt construction (in-context learning).** For every test task we retrieve the 4 most similar training tasks with TF-IDF (word 1–2-grams, cosine similarity over the task descriptions; a training task never retrieves itself) and put them in the chat as user/assistant demonstrations, the most similar one last. Each demonstration shows the task text, the required signature and the reference solution in one ```python block. The system prompt asks for one self-contained Python 3 function with the exact signature, standard library only, following the stated rules and edge cases literally, and no tests or explanation. Because the test tasks come with concrete `inputs`, the user message also lists up to 6 concrete calls (e.g. `extract_singly([(3, 4, 5), (4, 5, 7), (1, 4)])`), which tells the model the exact argument types.

**(b) Candidate generation (vLLM 0.34.0, fp16, tensor parallel over 2 T4 GPUs).**
| Model | Mode | Candidates per task | Decoding |
|---|---|---|---|
| Qwen3.5-9B | non-thinking | 1 greedy + 12 samples | greedy; T=0.8, top-p=0.95 |
| Qwen2.5-Coder-7B-Instruct | non-thinking | 1 greedy + 12 samples | greedy; T=0.8, top-p=0.95 |
| Qwen3-8B | thinking (`enable_thinking=True`) | 4 samples | T=0.6, top-p=0.95, top-k=20 (Qwen's recommended thinking setting), up to 6144 new tokens |
| Qwen3.5-9B | thinking | 4 samples | T=0.6, top-p=0.95, top-k=20, up to 8192 new tokens |

Thinking mode is ~10–30x slower than normal decoding on T4s (see Q4), so it is applied to the test tasks in order of increasing confidence of the non-thinking vote (the least certain tasks first) under a time budget; the reasoning text before `</think>` is discarded.

**(c) Post-processing and sandboxed execution.** From each generation we take the last fenced code block that defines the entry-point function (falling back to the raw text, and adding the signature if only a body was produced), then remove top-level asserts/prints/`__main__` blocks. Every candidate is executed on all of the task's inputs inside the WASI Python sandbox from the sample code (`wasi_python`; 10 s deadline, fuel and 512 MB memory limits). A candidate that crashes, times out or returns the wrong number of outputs is discarded. Outputs are normalized (tuples to lists, sets sorted, floats rounded to 1e-6 for grouping).

**(d) Weighted majority vote over output vectors.** Candidates whose output vectors over all inputs are identical form one cluster; each cluster's score is the sum of its members' weights and the outputs of the best cluster are written to `submission.csv`. Weights: non-thinking greedy candidate 1.5, non-thinking sampled candidate 1.0, Qwen3-8B thinking sample 5, Qwen3.5-9B thinking sample 3. The share of the winning cluster is used as a confidence score (to decide which tasks get thinking mode). The weights were chosen on our local validation set (below) and the public leaderboard.

**Local validation.** The 103 train + 31 dev tasks have hidden asserts, so we parse the call arguments out of the asserts to get `inputs` and evaluate exactly like on the test set (train tasks are scored leave-one-out, i.e. they never see themselves as a demonstration). All "eval" numbers in this report are accuracies on these 134 tasks (a task counts as solved when the chosen program passes all of its asserts).

2. (10%) Have you compared other methods like In-context learning? Can its performance be better than supervised fine-tuning? Please present your analysis. 

Answer:

Yes. Because of the size limits, supervised fine-tuning (SFT) is only allowed for models below 2B, while in-context learning (ICL) can use models up to 10B. We compared both on the same 134 eval tasks with greedy decoding (Kaggle T4, vLLM):

| Method | Model | Gradient? | pass@1 |
|---|---|---|---|
| zero-shot prompt | Qwen2.5-Coder-1.5B-Instruct | no | 0.582 |
| 4-shot ICL (TF-IDF retrieved demos) | Qwen2.5-Coder-1.5B-Instruct | no | 0.575 |
| LoRA SFT (2-fold cross-validation) | Qwen2.5-Coder-1.5B-Instruct | yes | 0.522 |
| 4-shot ICL | Qwen2.5-Coder-7B-Instruct | no | 0.672 |
| 4-shot ICL | Qwen3.5-9B | no | 0.694 |
| 4-shot ICL + sampling + execution vote (3 models) | ensemble | no | 0.761 |
| ... + Qwen3-8B thinking mode | ensemble | no | 0.791 |

SFT setup: LoRA (r=16, alpha=32, dropout 0.05, on all attention and MLP projections), AdamW lr 2e-4, batch 4, 3 epochs, loss only on the answer tokens, trained on the reference solutions of 67 tasks and evaluated on the other 67 (then the folds are swapped, so every task is evaluated by a model that never saw it). The mean training loss per batch dropped from about 0.49–0.53 in epoch 1 to about 0.12–0.13 in epoch 3.

Analysis:
- **ICL is clearly better than SFT here.** With the same 1.5B model, SFT is 5–6 points worse than both the zero-shot and the 4-shot prompt. The training set is tiny (about 67 examples per fold, 103 in total), and the model is already an instruction-tuned code model; three epochs drive the loss down to ~0.13, i.e. the model memorizes the specific MBPP reference solutions instead of learning anything general, and it likely weakens the instruction following it already had (e.g. following the rules stated in the description rather than the style of the memorized solutions).
- **The main advantage of ICL is that it allows much larger models.** The 10B limit for gradient-free methods lets us use 7–9B models, which are 10–12 points better than the 1.5B ICL model with greedy decoding alone, and 19–22 points better after sampling, voting and thinking. No amount of fine-tuning on 103 examples could close that gap for a 1.5B model.
- **The demonstrations themselves matter less than expected for the small model** (4-shot 0.575 vs zero-shot 0.582): with long prompts (4 demonstrations, ~1.5k tokens) the 1.5B model gets slightly distracted, and the task prompts are already well specified (signature + example calls). We still keep the demonstrations for the 7–9B models: they show the expected answer format (one clean code block with the exact function name, which simplifies extraction), and TF-IDF retrieval picks demonstrations of the same kind of problem (string, list, math), showing the expected style of solution. (We did not get a zero-shot vs 4-shot comparison for the 7B model, because that experiment shared the Kaggle session in which beam search did not finish.)

3. (10%) Have you tried Beam search, different temperatures, etc. How will they affect the final performance? Please present your analysis. 

Answer:

Yes. Experiment: Qwen2.5-Coder-1.5B-Instruct, same 4-shot ICL prompt, 134 eval tasks, Hugging Face `transformers.generate` (max 1024 new tokens). "pass@1" is the average accuracy of single samples, "vote" is our execution-based majority vote over the 8 samples, and "pass@8" is the fraction of tasks where at least one of the 8 samples is correct (the upper bound for any selection method).

| Decoding | pass@1 | vote (8 samples) | pass@8 | avg. length (chars) | time |
|---|---|---|---|---|---|
| greedy (beam 1) | 0.537 | – | – | 146 | 5 min |
| beam search, width 2 | 0.582 | – | – | 141 | 22 min |
| beam search, width 4 | **0.597** | – | – | 143 | 15 min |
| beam search, width 8 | **0.597** | – | – | 143 | 27 min |
| sampling T=0.2, 8 samples | 0.532 | 0.567 | 0.664 | 148 | 27 min |
| sampling T=0.6, 8 samples | 0.537 | **0.627** | **0.761** | 160 | 30 min |
| sampling T=1.0, 8 samples | 0.417 | 0.537 | 0.724 | 230 | 40 min |
| sampling T=1.4, 8 samples | 0.218 | 0.425 | 0.560 | 365 | 57 min |

(greedy gives 0.575 with vLLM fp16 on Kaggle versus 0.537 with Hugging Face fp16 locally; such small numerical differences between inference engines flip a few borderline tasks.)

Analysis:
- **Beam search helps a single output**: +6 points over greedy at width 4, because it finds a higher-likelihood program instead of committing to the first token choices; it saturates at width 4 (width 8 is the same accuracy, twice the time). However it still yields one (or a few very similar) programs, so it cannot benefit from voting. In practice, vLLM's beam search with the 7B model on T4s ran for more than 11 hours without finishing, so it is also the most expensive option.
- **Temperature trades single-sample quality for diversity.** Low temperature (0.2) gives near-greedy quality but the 8 samples are almost identical, so voting adds little (0.567) and pass@8 is only 0.664. At T=0.6 the samples are diverse but still mostly sensible: pass@8 rises to 0.761 and the execution vote reaches **0.627, better than every beam width**. At T≥1.0 the samples become long and often broken (average length grows from 150 to 365 characters, pass@1 drops to 0.22), and the vote degrades because the correct answer is no longer the majority.
- **Consequence for our system**: we use one greedy candidate (reliable) plus several sampled candidates at moderate temperature (T=0.8 for the 7–9B models, which tolerate a slightly higher temperature than the 1.5B model) and select with execution-based voting. Increasing the number of samples steadily helps (see Q4: 0.694 → 0.761 for two models as the samples per model go from 0 to 12). For thinking mode we follow Qwen's recommendation (T=0.6, top-p 0.95, top-k 20); greedy decoding is discouraged for thinking models because it tends to produce endless repetitions.

4. (10%) Anything that can strengthen your report.

Answer:

**(a) Model ablation (eval, run 1: 1 greedy + 12 samples per model, non-thinking).**
| Model | greedy | vote | oracle (any candidate correct) |
|---|---|---|---|
| Qwen3.5-9B | 0.694 | 0.731 | 0.784 |
| Qwen3-8B (non-thinking) | 0.634 | 0.657 | 0.694 |
| Qwen2.5-Coder-7B-Instruct | 0.672 | 0.731 | 0.851 |
| 3-model ensemble vote | – | 0.761 | 0.888 |
| Qwen3-8B thinking (4 samples) | – | 0.754 | 0.799 |
| Qwen3.5-9B thinking (4 samples) | – | 0.746 | 0.791 |

The coder model is not the best single model but has by far the most diverse candidates (oracle 0.851), so it complements the general models in the vote. Non-thinking Qwen3-8B was the weakest and is replaced by its thinking mode in the final system (this swap raised eval from 0.761 to 0.791).

**(b) More samples help.** Vote accuracy / oracle on eval with greedy + k sampled candidates per model (Qwen3.5-9B + Coder-7B): k=0: 0.694 / 0.791, k=1: 0.731 / 0.836, k=4: 0.739 / 0.866, k=8: 0.754 / 0.881, k=12: 0.761 / 0.888. The gap between vote and oracle (~13 points) shows that the remaining errors are mostly selection errors: a correct program exists but the majority agrees on a wrong one (often when the description is ambiguous and several models share the same reading of it).

**(c) The vote confidence is well calibrated, which tells us where to spend compute.**
| winning-cluster share | eval tasks | eval accuracy | test tasks |
|---|---|---|---|
| < 0.5 | 23 | 0.43 | 56 |
| 0.5–0.8 | 31 | 0.68 | 97 |
| 0.8–0.9 | 13 | 0.85 | 67 |
| ≥ 0.9 | 67 | 0.90 | 380 |

Thinking mode costs 69 s (Qwen3.5-9B) to 89 s (Qwen3-8B) of T4x2 time per task for 4 samples, versus 2–6 s per task for 13 non-thinking candidates (about 10–30x), and about 10% of Qwen3-8B's thinking traces did not finish within 6144 tokens. With Kaggle's 12-hour sessions and weekly GPU quota we therefore ran it first on the least confident test tasks.

**(d) Leaderboard progression (public score).**
| Submission | public |
|---|---|
| 3 models, ICL + execution vote (non-thinking) | 0.875 |
| same candidates, re-weighted vote | 0.870 |
| + Qwen3-8B thinking on the 153 least confident test tasks (8B non-thinking removed) | 0.885 |
| + Qwen3.5-9B thinking on the 154 least confident test tasks (weights 5 / 1) | 0.900 |
| thinking weights 5 / 3 | **0.905** |
| thinking weights 10 / 10 | 0.905 |

Interestingly, giving thinking candidates more weight lowered the eval accuracy (0.791 → 0.761) but did not hurt (or helped) the public score. Our hypothesis: the eval tasks use the original MBPP descriptions, while the test descriptions were clarified by the TAs; with precise descriptions careful reasoning pays off more, while on the vaguer MBPP texts the non-thinking models' "most conventional" guess more often matches the hidden asserts. This is also why we did not tune the weights on eval alone.

**(e) Engineering notes.** vLLM 0.34.0 needed two small patches on Kaggle's T4 image: its kernel warm-up unconditionally imports a CuTe-DSL (`cutlass`) module used only by MiniMax-M3, which we made optional, and FlashInfer's JIT (needed by Qwen3.5) links against `libcuda.so`, which we symlink into a writable directory. Qwen3.5-9B is a hybrid model with Mamba-style layers, whose cache blocks limit `max_num_seqs`; it must be lowered (128) when little GPU memory is left. Long thinking runs are generated in chunks under a time budget so that a 12-hour session always saves its finished results.

5. Generative AI Usage Statement

Answer:

I used Claude (Anthropic, through the Claude Code agent) extensively in this assignment. Under my direction it designed and implemented most of the system (prompt construction, vLLM generation, candidate post-processing, sandboxed execution and voting, and the vLLM compatibility patches for Kaggle), wrote and ran the experiment scripts for Q2/Q3 (on Kaggle and on my local GPU), submitted the notebooks to Kaggle, analyzed the results and drafted this report. I provided the assignment requirements and constraints, made the decisions on what to run and where, and reviewed the code, the results and the report; all numbers come from our own runs. Code cells written with Claude's help are marked with a comment in the notebook. Generative AI was not used to produce the competition outputs themselves: they come only from the three open-weight models listed in Q1, run on Kaggle (no external API, no external training data).

References: the sandbox runner and the submission format are adapted from the course's `sample_code.ipynb`; models from https://huggingface.co/Qwen (Qwen3.5-9B, Qwen3-8B, Qwen2.5-Coder-7B-Instruct, Qwen2.5-Coder-1.5B-Instruct), with the thinking-mode sampling settings from the Qwen3 model card (https://huggingface.co/Qwen/Qwen3-8B); inference engine vLLM (https://github.com/vllm-project/vllm); the execution-based selection follows the idea of MBR-exec (Shi et al., 2022, https://arxiv.org/abs/2204.11454) and AlphaCode's clustering of programs by behaviour (Li et al., 2022, https://arxiv.org/abs/2203.07814).
