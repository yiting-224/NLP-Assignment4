# Report

Your Kaggle username: 17568160

Your public leaderboard score: 0.955 (selected submission `m15_15.csv`, produced by this notebook)

Your private leaderboard score: (available after the competition closes on 12/23)

1. (10%) Please describe the details of your implementation for the code generation system. (Please list all the models you use)

Language Model List: 
- `Qwen/Qwen2.5-Coder-7B-Instruct` (7.6B; inference only, in-context learning, non-thinking)
- `Qwen/Qwen3-8B` (8.2B; inference only, in-context learning, thinking mode)
- `ibm-granite/granite-4.2-8b` (8.8B; inference only, in-context learning, thinking mode)

These three open-weight models are the whole final system. They are downloaded from Hugging Face and run on Kaggle (2 x T4) with vLLM. No gradient computation is involved, every model is below 10B parameters, and no external API or external training data is used. Models used only in experiments, and not in the final system: `Qwen/Qwen3.5-9B` (part of earlier submissions, replaced by Granite, see Q4), `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` (tested on eval as a replacement candidate, see Q4) and `Qwen/Qwen2.5-Coder-1.5B-Instruct` (Q2/Q3 experiments, including LoRA SFT on a model below 2B).

Answer:

The system is "sample many programs, run them, and let the outputs vote" (execution-based self-consistency), organised as a **cascade**. A cheap model writes candidates for every task, a reasoning model adds candidates for every task, and the expensive reasoning of a third model is spent only where the vote is not yet decisive.

**(a) Prompt construction (in-context learning).** For every test task we retrieve the 4 most similar training tasks with TF-IDF (word 1–2-grams, cosine similarity over the task descriptions; a training task never retrieves itself). They go into the chat as user/assistant demonstrations, the most similar one last. Each demonstration shows the task text, the required signature and the reference solution in one ```python block. The system prompt asks for one self-contained Python 3 function with the exact signature, standard library only, following the stated rules and edge cases literally, with no tests or explanation. The test tasks come with concrete `inputs`, so the user message also lists up to 6 concrete calls (e.g. `extract_singly([(3, 4, 5), (4, 5, 7), (1, 4)])`), which tells the model the exact argument types. All three models get the same prompt; for the thinking models the chat template is called with `enable_thinking=True`.

**(b) Candidate generation: five stages (vLLM 0.34.0, fp16, tensor parallel over 2 T4 GPUs).**
| Stage | Model | Tasks | Candidates per task | Decoding |
|---|---|---|---|---|
| 1 | Qwen2.5-Coder-7B-Instruct, non-thinking | all 600 | 1 greedy + 12 samples | greedy; T=0.8, top-p 0.95; ≤ 1024 tokens |
| 2 | Qwen3-8B, thinking | all 600 | 4 samples | T=0.6, top-p 0.95, top-k 20 (model card); ≤ 6144 tokens |
| 3 | Qwen3-8B, thinking, long budget | 37 tasks where ≥ 2 of the 4 stage-2 samples gave no usable program | 4 samples | same; ≤ 20480 tokens |
| 4 | Granite-4.2-8B, thinking | 187 tasks with a small vote margin (see (d)) | 4 samples | T=1.0, top-p 0.95 (model card); ≤ 8192 tokens |
| 5 | Granite-4.2-8B, thinking, new seed | 39 tasks whose vote is still close | 4 more samples | same |

The reasoning text before `</think>` is discarded. Approximate cost on T4 x2: 2 s per task for stage 1, 47 s per task for stage 2, about 8 minutes per task for stage 3, and 2.5–3.5 minutes per task for Granite. The whole run takes about 25 GPU-hours. Each stage saves its outputs, so the run is split over several 12-hour Kaggle sessions, and the notebook resumes where it stopped.

**(c) Post-processing and sandboxed execution.** From each generation we take the last fenced code block that defines the entry-point function. If there is none we fall back to the raw text, adding the signature if only a body was produced. Then we remove top-level asserts, prints and `__main__` blocks. Every candidate is executed on all of the task's inputs inside the WASI Python sandbox from the sample code (`wasi_python`; 10 s deadline, fuel and 512 MB memory limits). A candidate that crashes, times out or returns the wrong number of outputs is discarded. Outputs are normalized for grouping: tuples become lists, sets are sorted, and floats are rounded to 1e-6.

**(d) Weighted majority vote and the margin cascade.** Candidates whose output vectors over all inputs are identical form one cluster. A cluster's score is the sum of its members' weights, and the outputs of the best cluster are written to `submission.csv`. Weights per candidate:

| Candidate | Weight |
|---|---|
| Coder greedy | 1.5 |
| Coder sample | 1 |
| Qwen3-8B thinking sample | 10 |
| Granite thinking sample | 15 |

The *margin* of a task is the score of the winning cluster minus the runner-up. With weight 10, four agreeing Qwen3 samples (40) outweigh all 13 Coder candidates (13.5), and the Coder decides only when Qwen3 is split or fails. A third voter with 4 samples of weight w can only change a task whose margin is at most 4w. Granite is therefore run only on the tasks with a small Coder + Qwen3 margin:
- First, the 122 tasks with margin ≤ 40, i.e. those a Granite weight of 10 could flip, sorted by margin.
- Then the tasks that could flip under the other weightings we considered (Qwen3 3 / Granite 5, Qwen3 5 / Granite 8).
- Our Kaggle time budget covered the first 187 of these 287 tasks.

Finally, 4 extra Granite samples were generated for the 39 tasks whose margin with the final weights was still ≤ 60 (= 4 x 15). The tie-break is first-seen in the order Coder, Qwen3, Granite, Qwen3-long, Granite-extra.

The weights were chosen with the local validation set and the public leaderboard (Q4). The notebook reproduces the selected submission exactly from the stage outputs of our Kaggle sessions; we checked this by running its selection and voting code locally on those outputs.

**Local validation.** The 103 train + 31 dev tasks have hidden asserts. We parse the call arguments out of the asserts to get `inputs`, and evaluate exactly as on the test set. Train tasks are scored leave-one-out, i.e. they never see themselves as a demonstration. All "eval" numbers in this report are accuracies on these 134 tasks; a task counts as solved when the chosen program passes all of its asserts.

2. (10%) Have you compared other methods like In-context learning? Can its performance be better than supervised fine-tuning? Please present your analysis. 

Answer:

Yes. Because of the size limits, supervised fine-tuning (SFT) is only allowed for models below 2B, while in-context learning (ICL) can use models up to 10B. We compared both on the same 134 eval tasks (Kaggle T4, vLLM). The first five rows use greedy decoding:

| Method | Model | Gradient? | eval accuracy |
|---|---|---|---|
| zero-shot prompt | Qwen2.5-Coder-1.5B-Instruct | no | 0.582 |
| 4-shot ICL (TF-IDF retrieved demos) | Qwen2.5-Coder-1.5B-Instruct | no | 0.575 |
| LoRA SFT (2-fold cross-validation) | Qwen2.5-Coder-1.5B-Instruct | yes | 0.522 |
| 4-shot ICL, greedy | Qwen2.5-Coder-7B-Instruct | no | 0.672 |
| 4-shot ICL, greedy | Qwen3.5-9B | no | 0.694 |
| 4-shot ICL + 13 candidates + execution vote | Qwen2.5-Coder-7B-Instruct | no | 0.731 |
| 4-shot ICL, thinking mode, 4 samples + vote | Qwen3-8B | no | 0.754 |
| 4-shot ICL, Coder-7B + Qwen3-8B thinking, weighted vote | 2 models | no | 0.784 |
| final system (+ Granite-4.2-8B thinking, Q1) | 3 models | no | 0.784–0.799 |

SFT setup:
- Model and adapter: LoRA (r=16, alpha=32, dropout 0.05) on all attention and MLP projections.
- Training: AdamW, lr 2e-4, batch 4, 3 epochs, with the loss only on the answer tokens.
- Cross-validation: trained on the reference solutions of 67 tasks and evaluated on the other 67, then the folds are swapped, so every task is evaluated by a model that never saw it.
- Loss: the mean training loss per batch dropped from about 0.49–0.53 in epoch 1 to about 0.12–0.13 in epoch 3.

Analysis:
- **ICL is clearly better than SFT here.** With the same 1.5B model, SFT is 5–6 points worse than both the zero-shot and the 4-shot prompt.
  - The training set is tiny: about 67 examples per fold, 103 in total.
  - The model is already an instruction-tuned code model. Three epochs drive the loss down to ~0.13, i.e. the model memorizes the specific MBPP reference solutions instead of learning anything general.
  - It likely also weakens the instruction following it already had, e.g. following the rules stated in the description rather than the style of the memorized solutions.
- **The main advantage of ICL is that it allows much larger models.** The 10B limit for gradient-free methods lets us use 7–9B models.
  - With greedy decoding alone they are 10–12 points better than the 1.5B ICL model.
  - After sampling, voting and thinking they are about 20 points better.
  - Gradient-free use of larger models also allows *reasoning* (thinking) models, which no 1.5B fine-tune on 103 examples can replace.
- **The demonstrations themselves matter less than expected for the small model** (4-shot 0.575 vs zero-shot 0.582). With long prompts (4 demonstrations, ~1.5k tokens) the 1.5B model gets slightly distracted, and the task prompts are already well specified (signature + example calls).
  - We still keep the demonstrations for the 7–9B models. They show the expected answer format: one clean code block with the exact function name, which simplifies extraction.
  - TF-IDF retrieval also picks demonstrations of the same kind of problem (string, list, math), showing the expected style of solution.
  - We have no zero-shot vs 4-shot comparison for the 7B model: that experiment shared the Kaggle session in which beam search did not finish.

3. (10%) Have you tried Beam search, different temperatures, etc. How will they affect the final performance? Please present your analysis. 

Answer:

Yes. Experiment setup:
- Qwen2.5-Coder-1.5B-Instruct, same 4-shot ICL prompt, 134 eval tasks.
- Hugging Face `transformers.generate`, max 1024 new tokens.
- Metrics: "pass@1" is the average accuracy of single samples, "vote" is our execution-based majority vote over the 8 samples, and "pass@8" is the fraction of tasks where at least one of the 8 samples is correct (the upper bound for any selection method).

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

Greedy gives 0.575 with vLLM fp16 on Kaggle versus 0.537 with Hugging Face fp16 locally; such small numerical differences between inference engines flip a few borderline tasks.

Analysis:
- **Beam search helps a single output.** It gains 6 points over greedy at width 4, because it finds a higher-likelihood program instead of committing to the first token choices.
  - It saturates at width 4: width 8 gives the same accuracy in twice the time.
  - It still yields one (or a few very similar) programs, so it cannot benefit from voting.
  - It is also the most expensive option: vLLM's beam search with the 7B model on T4s ran for more than 11 hours without finishing.
- **Temperature trades single-sample quality for diversity.**
  - At low temperature (0.2) the quality is near-greedy, but the 8 samples are almost identical. Voting adds little (0.567) and pass@8 is only 0.664.
  - At T=0.6 the samples are diverse but still mostly sensible. pass@8 rises to 0.761 and the execution vote reaches **0.627, better than every beam width**.
  - At T≥1.0 the samples become long and often broken: average length grows from 150 to 365 characters and pass@1 drops to 0.22. The vote degrades because the correct answer is no longer the majority.
- **Thinking models need sampling, a sufficient token budget and enough samples.**
  - We use the model cards' settings: Qwen3 T=0.6, top-p 0.95, top-k 20; Granite T=1.0, top-p 0.95. Greedy decoding is discouraged for reasoning models because it tends to loop.
  - With a 6144-token budget, 1.7–10.5% of Qwen3-8B's reasoning traces did not finish, and those samples are lost; the hardest tasks were hit most.
  - Retrying the 37 tasks with ≥ 2 lost samples at 20480 tokens cut the unfinished share to 3.4%, and 36 of the 37 tasks then had at least 2 finished samples.
  - More samples help with diminishing returns. On the 119 eval tasks with all models, using k of the 4 thinking samples per model gives 91.6 (k=1), 92.9 (k=2), 93.4 (k=3) and 94.0 (k=4) solved tasks, averaged over all subsets.
  - Granite samples matter more than Qwen3 samples: 4 Granite + 2 Qwen3 samples give 94.2, but 4 Qwen3 + 2 Granite give 92.3. This is why stage 5 adds Granite samples and not Qwen3 samples.
- **Consequence for our system.** We use one greedy candidate (reliable) plus sampled candidates at moderate temperature (T=0.8 for the 7B Coder, which tolerates a slightly higher temperature than the 1.5B model), and select with execution-based voting rather than beam search. Increasing the number of non-thinking samples also steadily helps (Q4).

4. (10%) Anything that can strengthen your report.

Answer:

**(a) Single models (eval; 4-shot ICL; the 119 eval tasks where all models were run).**
| Model | Mode | candidates | per-sample acc. | vote | oracle (any candidate correct) |
|---|---|---|---|---|---|
| Qwen2.5-Coder-7B-Instruct | non-thinking | 13 | – | 0.714 | 0.840 |
| Qwen3-8B | thinking | 4 | 0.716 | 0.731 | 0.782 |
| Qwen3.5-9B | thinking | 4 | 0.706 | 0.723 | 0.773 |
| Granite-4.2-8B | thinking | 4 | **0.752** | **0.773** | 0.782 |

Two further observations:
- **The models are complementary.** The Coder model is not the best voter, but it has by far the most diverse candidates (highest oracle). It also decides the tasks where the thinking models fail or disagree.
- **Granite is the strongest single model and the most reliable.** Only 16 of its 476 samples gave no usable program, against 45 for Qwen3-8B.

**(b) Ablations (eval accuracy on 134 tasks; public score of the corresponding submission).**
| System | eval | public |
|---|---|---|
| Qwen3.5-9B + Qwen3-8B + Coder-7B, all non-thinking (first submission) | 0.761 | 0.875 |
| Coder-7B + Qwen3-8B thinking (w10) + Qwen3.5-9B thinking (w3) | 0.791 | 0.935 |
| same + Qwen3.5-9B non-thinking votes | – | 0.920 |
| same without the Coder (thinking votes only) | – | 0.915 |
| same with the Coder weight doubled | 0.806 | 0.930 |
| Coder-7B + Qwen3-8B thinking only (no third voter) | 0.784 | 0.925 |
| + Qwen3.5-9B thinking as third voter, + long Qwen3 retry | 0.791 | 0.935 |
| + Granite-4.2-8B thinking as third voter (w5 / w10 / w15 / w20) | 0.799 | 0.935 / 0.945 / **0.950** / 0.950 |
| + 4 extra Granite samples on close tasks (final, w15) | 0.784 | **0.955** |

The third voter is worth 2 public tasks with Qwen3.5-9B. With Granite it is worth 5 tasks (6 with the extra samples). Because the number of language models is limited to 3, Granite *replaces* Qwen3.5-9B.

**(c) Why a cascade: a third voter only matters where the vote is close.** On eval, Granite's effect depends on the Coder + Qwen3 margin:

| Coder + Qwen3 margin | eval tasks | no Granite | Granite w10 | Granite w15 | Granite alone |
|---|---|---|---|---|---|
| ≤ 40 (Qwen3 split or failing) | 48 | 25 | 27 | 28 | 28 |
| > 40 (Qwen3 unanimous) | 71 | 67 | 67 | 66 | 64 |

Granite fixes close tasks. On tasks where Qwen3 is unanimous, overriding it is slightly harmful, because 8B + Coder are right 94% of the time there. Running Granite only on the low-margin tasks therefore loses nothing. It saves about two thirds of Granite's ~2.5 min/task, which is what made the third model affordable within Kaggle's weekly GPU quota.

**(d) The vote confidence is well calibrated, which tells us where to spend compute.** These numbers are for the first, non-thinking system:

| winning-cluster share | eval tasks | eval accuracy | test tasks |
|---|---|---|---|
| < 0.5 | 23 | 0.43 | 56 |
| 0.5–0.8 | 31 | 0.68 | 97 |
| 0.8–0.9 | 13 | 0.85 | 67 |
| ≥ 0.9 | 67 | 0.90 | 380 |

**(e) Things that did not help.**
1. *LLM-as-judge reranking.* Qwen3-8B and Qwen3.5-9B, in thinking mode, judged the top candidate programs of each task, and their verdicts were added to the vote. Public stayed at 0.905 for both mixing weights. The judges often ran out of tokens: only about three quarters (Qwen3-8B) and under half (Qwen3.5-9B) of the judgements finished within 6144 tokens.
2. *Per-input voting* (vote separately for each test input instead of the whole output vector): 107 vs 107 on eval, and only 2 test tasks changed.
3. *More samples from the same model.* The thinking vote saturates at 2–3 samples per model; cross-model diversity matters more (Q3).
4. *Extra Granite samples, as seen on eval.* On the 26 eval tasks that received them they cost 2 tasks, while on the public leaderboard they gained 1 task. Both effects are within noise.
5. *A long-budget Granite retry*, tried after the final submission and analogous to the Qwen3 retry.
   - On 18 test tasks, ≥ 2 of the 4 Granite samples gave no usable program. 51 of those 72 samples had not finished reasoning within 8192 tokens.
   - We re-ran Granite (4 new samples, 20480 tokens) on the 11 of them with a vote margin ≤ 60, plus 4 eval tasks chosen by the same rule. Only 6 of the 60 new samples were unfinished.
   - Mostly the new samples confirmed the current answer. They changed 2 test answers, and the public score dropped from 0.955 to 0.950. On eval nothing changed (1 of the 4 tasks solved). We therefore did not add this stage.
6. *Re-weighting the existing candidates.* Coder weights ×0.5 to ×2, a larger greedy weight, and Qwen3-8B *non-thinking* candidates as extra votes changed no graded test answer. The only differences were int vs. float, or floats differing by about 1e-11, which the grader treats as equal. With the current models, only new candidates can still change the result.
7. *A different 9B model in place of Qwen3-8B or the Coder.* `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` is an agentic-coding fine-tune of Qwen3.5-9B. We screened it on the 119 eval tasks that have all models:
   - Thinking mode: 79 tasks solved by its vote, against 87 for Qwen3-8B and 92 for Granite.
   - Non-thinking (13 candidates): 77, against 85 for the Coder.
   - Swapped into the system it gave 105 / 106 of 134, which is no real change, so we kept the final system.
   - An observation on prompting: with our answer-only demonstrations, the model imitated them and skipped its reasoning (an empty `<think></think>`) until we started the assistant turn with `<think>`. Even then, its reasoning was short (median 220 characters).

**(f) Eval and public leaderboard disagree, so we never tuned on one alone.** Giving the thinking models more weight lowered eval (0.791 → 0.761 in an early system) while the public score went up (0.900 → 0.905; later 0.910 → 0.920 for Qwen3 weight 5 → 10). Most remaining eval errors are tasks where the Coder is right and the thinking models agree on a different reading of the description.

Our hypothesis: the eval tasks use the original MBPP descriptions, while the test descriptions were clarified by the TAs. With precise descriptions, careful reasoning pays off more. On the vaguer MBPP texts, the non-thinking model's "most conventional" guess more often matches the hidden asserts.

We therefore chose weights that were good on both, preferring public-leaderboard evidence for weights of the reasoning models.

**(g) Leaderboard progression (public score).**
| Submission | public |
|---|---|
| 3 models, ICL + execution vote (non-thinking) | 0.875 |
| + Qwen3-8B thinking on the 153 least confident test tasks (8B non-thinking removed) | 0.885 |
| + Qwen3.5-9B thinking on the least confident tasks (weights 5 / 3) | 0.905 |
| LLM-judge rerank (two mixing weights) | 0.905 |
| Qwen3-8B thinking on all 600 tasks (weight 10) | 0.920 |
| Qwen3.5-9B non-thinking votes removed | 0.935 |
| Qwen3.5-9B replaced by Granite-4.2-8B thinking on 187 low-margin tasks (w10), + Qwen3-8B long retry | 0.945 |
| Granite weight 15 | 0.950 |
| + 4 extra Granite samples on the 39 closest tasks (**final**) | **0.955** |

**(h) Engineering notes.**
- *vLLM on Kaggle.* vLLM 0.34.0 needed two small patches on Kaggle's T4 image:
  - Its kernel warm-up unconditionally imports a CuTe-DSL (`cutlass`) module used only by MiniMax-M3; we made that import optional.
  - FlashInfer's JIT links against `libcuda.so`, which we symlink into a writable directory.
- *Resumable stages.* Every generation stage runs in chunks under a time budget and saves its outputs, so a 12-hour session always keeps its finished results and a new session resumes it.
- *How the submission was produced.* The generations behind the submission were produced in several such sessions (one per stage, or per subset of tasks) with the same code. The only difference: in those sessions the TF-IDF vocabulary was fit on that session's subset of test tasks, which can change a retrieved demonstration for a few tasks.
- *Margin computation.* Computing the margin needs the executed outputs of the earlier stages, so execution runs after each stage rather than once at the end.

5. Generative AI Usage Statement

Answer:

I used Claude (Anthropic, through the Claude Code agent) extensively in this assignment. Under my direction it:
- designed and implemented most of the system: prompt construction, vLLM generation, candidate post-processing, sandboxed execution and voting, the margin cascade, and the vLLM compatibility patches for Kaggle;
- wrote and ran the experiment and analysis scripts, on Kaggle and on my local GPU;
- pushed the notebooks to Kaggle, submitted the CSVs, and analyzed the results;
- drafted this report.

My part: I provided the assignment requirements and constraints, made the decisions on what to run and where, and reviewed the code, the results and the report. All numbers come from our own runs. Code cells written with Claude's help are marked with a comment in the notebook.

Generative AI was not used to produce the competition outputs themselves. They come only from the three open-weight models listed in Q1, run on Kaggle; no external API and no external or LLM-generated training data were used.

References:
- The sandbox runner and the submission format are adapted from the course's `sample_code.ipynb`.
- Models: https://huggingface.co/Qwen (Qwen2.5-Coder-7B-Instruct, Qwen3-8B, Qwen3.5-9B, Qwen2.5-Coder-1.5B-Instruct) and https://huggingface.co/ibm-granite/granite-4.2-8b; tested only: https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B. The thinking-mode sampling settings come from the model cards.
- Inference engine: vLLM (https://github.com/vllm-project/vllm).
- The execution-based selection follows the idea of MBR-exec (Shi et al., 2022, https://arxiv.org/abs/2204.11454) and AlphaCode's clustering of programs by behaviour (Li et al., 2022, https://arxiv.org/abs/2203.07814).
