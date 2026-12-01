
# vLLM 0.34.0 on Kaggle: its kernel warmup always imports MiniMax-M3 CuTe-DSL kernels, which need the
# `cutlass` module. Kaggle's spawned engine processes cannot import it, so the engine crashed at start-up.
# That warmup only matters for MiniMax-M3 models, so make the import optional (a no-op for Qwen models).
import importlib.util, os, pathlib
_spec = importlib.util.find_spec("nvidia_cutlass_dsl")
if _spec is not None:
    os.environ["PYTHONPATH"] = os.path.join(list(_spec.submodule_search_locations)[0], "dsl_packages") + os.pathsep + os.environ.get("PYTHONPATH", "")
_kw = pathlib.Path(importlib.util.find_spec("vllm").origin).parent / "model_executor" / "warmup" / "kernel_warmup.py"
_src = _kw.read_text()
_old = '        from vllm.model_executor.warmup.minimax_m3_msa_warmup import (\n            minimax_m3_msa_warmup,\n        )\n\n        minimax_m3_msa_warmup(worker)\n'
_new = '        try:\n            from vllm.model_executor.warmup.minimax_m3_msa_warmup import (\n                minimax_m3_msa_warmup,\n            )\n        except ImportError:\n            minimax_m3_msa_warmup = None\n        if minimax_m3_msa_warmup is not None:\n            minimax_m3_msa_warmup(worker)\n'
if _old in _src:
    _kw.write_text(_src.replace(_old, _new))
    print("patched", _kw)

# FlashInfer JIT (used by Qwen3.5) links with -lcuda, but the Kaggle image has no libcuda.so dev symlink and
# /usr/local/cuda is read-only. Put a libcuda.so -> driver libcuda.so.1 link in a writable dir on LIBRARY_PATH.
import glob
try:
    _cands = [p for d in ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib",
                          "/usr/lib/wsl/lib", "/usr/local/cuda/compat"]
              for p in glob.glob(d + "/libcuda.so.1")]
    if not _cands:
        _cands = [p for p in glob.glob("/usr/**/libcuda.so.1", recursive=True) if ".julia" not in p]
    print("libcuda:", _cands[:3])
    if _cands:
        _stub = pathlib.Path("/tmp/cudastub"); _stub.mkdir(exist_ok=True)
        _l = _stub / "libcuda.so"
        if not _l.is_symlink():
            _l.symlink_to(_cands[0])
        os.environ["LIBRARY_PATH"] = str(_stub) + os.pathsep + os.environ.get("LIBRARY_PATH", "")
except Exception as _e:
    print("libcuda link skipped:", _e)
