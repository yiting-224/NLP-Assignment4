"""Eval-only screen of EssentialAI/rnj-1.5-instruct (8.31B parameters, non-thinking) as a replacement for the Coder seat.
Experiment only, not part of the submitted system. (Written with the help of Claude, a generative AI assistant.)
One load of the model, two sampling settings to compare (a final system may use only ONE of them):
  key "#T0.8" = greedy + 12 samples at T=0.8 (the Coder's setting), key "#T0.4" = 12 samples at T=0.4 (card advice: low T)."""
import json, subprocess
M = "EssentialAI/rnj-1.5-instruct"; OUT = "rnj/rnj.ipynb"
extra = 'LLM_KWARGS = {"%s": {"max_num_seqs": 128}}' % M
subprocess.run(["python3", "build_nb.py", OUT, "--models", M, "--nsamples", "12", "--temperature", "0.8",
                "--test", "0", "--extra", extra], check=True)
nb = json.load(open(OUT)); src = ["".join(c["source"]) for c in nb["cells"]]

FIX = r'''
# rnj-1.5 (Gemma3 architecture) on T4: no bf16 on this GPU, and vLLM refuses fp16 because Gemma3's residual stream exceeds
# the fp16 range. Every reader of the residual stream is an RMSNorm (scale invariant), so we run the residual stream at
# 1/64 of its size: embeddings * 64 -> * 1, outputs of both post-norms * 1/64, and the eps of the reading norms * 1/64^2.
# The computed function is unchanged. (Code written with the help of Claude, a generative AI assistant.)
import pathlib, importlib.util
_root = pathlib.Path(importlib.util.find_spec("vllm").origin).parent
def _patch(rel, pairs):
    p = _root / rel; s = p.read_text()
    for a, b in pairs:
        assert s.count(a) == 1, (rel, s.count(a), a[:70])
        s = s.replace(a, b)
    p.write_text(s); print("patched", rel)
_patch("config/model.py", [('    "gemma3_text": "Numerical instability. Please use bfloat16 or float32 instead.",\n', "")])
_ln = (_root / "model_executor/layers/layernorm.py").read_text()
_i = _ln.index("class GemmaRMSNorm"); _a = "        weight = self.weight.float() + 1.0\n"
assert _a in _ln[_i:]
(_root / "model_executor/layers/layernorm.py").write_text(
    _ln[:_i] + _ln[_i:].replace(_a, '        weight = (self.weight.float() + 1.0) * getattr(self, "residual_scale", 1.0)\n', 1))
_patch("model_executor/models/rnj1.py", [
    ("        self.post_feedforward_layernorm = GemmaRMSNorm(\n            config.hidden_size, eps=config.rms_norm_eps\n        )\n",
     "        self.post_feedforward_layernorm = GemmaRMSNorm(\n            config.hidden_size, eps=config.rms_norm_eps\n        )\n"
     "        self.post_attention_layernorm.residual_scale = 1.0 / 64\n"
     "        self.post_feedforward_layernorm.residual_scale = 1.0 / 64\n"
     "        self.input_layernorm.variance_epsilon = config.rms_norm_eps / 64**2\n"
     "        self.pre_feedforward_layernorm.variance_epsilon = config.rms_norm_eps / 64**2\n"),
    ("        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n",
     "        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps / 64**2)\n"),
    # v2: plain RoPE. The config's yarn (factor 20, for 160k contexts) clearly hurts our short prompts: the reference solutions
    # of 12/12 checked eval tasks are more likely with plain RoPE (mean log-prob -0.39 vs -0.67, float32 check, an/check_rnj_rope.py).
    ("            rope_parameters = config.rope_parameters\n\n        self.rotary_emb",
     "            rope_parameters = config.rope_parameters\n        rope_parameters = {'rope_type': 'default', 'rope_theta': 10000}\n\n        self.rotary_emb"),
    ("        normalizer = self.config.hidden_size**0.5\n", "        normalizer = self.config.hidden_size**0.5 / 64\n"),
])
'''
k = next(i for i, s in enumerate(src) if "kernel_warmup.py" in s)
nb["cells"].insert(k + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": FIX.strip("\n")})
def rep(a, b):
    n = 0
    for c in nb["cells"]:
        s = "".join(c["source"])
        if a in s: n += s.count(a); c["source"] = s.replace(a, b)
    assert n == 1, (n, a[:80])
rep("    t = time.time()\n    if think:\n", '''    if tok.bos_token and tok("x").input_ids[0] == tok.bos_token_id:   # the template already writes BOS: avoid a double BOS
        prompts = [p[len(tok.bos_token):] if p.startswith(tok.bos_token) else p for p in prompts]
    t = time.time()
    if think:
''')
rep('''        s_out = llm.generate(prompts, sampled) if N_SAMPLES else [None] * len(rows)
''', '''        s_out = llm.generate(prompts, sampled)
        for i in (0, 1):
            print("SANITY", rows[i]["task_id"], repr(g_out[i].outputs[0].text[:600]), g_out[i].outputs[0].finish_reason)
        low = SamplingParams(n=N_SAMPLES, temperature=0.4, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS, seed=SEED)
        l_out = llm.generate(prompts, low)
        raw[model_name + "#T0.4"] = [[o.text for o in x.outputs] for x in l_out]
''')
rep("        raw[m] = generate_all(m, all_rows)\n    json.dump(raw", '        raw[m + "#T0.8"] = generate_all(m, all_rows)\n    json.dump(raw')
rep("MODELS = [m for m in MODELS if m in raw]\n", "MODELS = sorted(raw, reverse=True)   # T0.8 (greedy first), then T0.4\n")
json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
json.dump({"id": "yiting224/hw4-rnj", "title": "hw4-rnj", "code_file": "rnj.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True,
           "competition_sources": ["nthu-nlp-2026-assignment-4-code-generation"], "dataset_sources": [], "kernel_sources": [],
           "model_sources": []}, open("rnj/kernel-metadata.json", "w"))
import ast
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code": ast.parse("\n".join(l if not l.startswith("!") else "pass" for l in s.splitlines()))
print("ok", len(nb["cells"]), "cells")
