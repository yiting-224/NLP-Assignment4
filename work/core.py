import ast
import collections
import json
import re
import textwrap
from concurrent.futures import ThreadPoolExecutor

from wasi_python import run as run_in_sandbox

FENCED_CODE = re.compile(
    r"\x60{3}(?:python|py|python3)?[ \t]*\n(.*?)(?:\n[ \t]*\x60{3}|\Z)",
    flags=re.DOTALL | re.IGNORECASE,
)


def strip_thinking(raw):
    # Reasoning models may emit <think> ... </think>; keep only the final answer.
    if "</think>" in raw:
        raw = raw.split("</think>")[-1]
    return raw


def clean_code(raw, row):
    raw = strip_thinking(raw)
    snippets = FENCED_CODE.findall(raw) or [raw]
    entry = re.escape(row["entry_point"])
    for snippet in reversed(snippets):
        source = textwrap.dedent(snippet).strip()
        if re.search(rf"(?m)^def[ \t]+{entry}\s*\(", source):
            return drop_tests(source) + "\n"
    source = textwrap.dedent(snippets[0]).strip()
    if not source:
        return ""
    if not re.search(r"(?m)^def[ \t]+", source):
        signature = row["prompt"].split("Implement this Python function:\n")[-1].strip()
        source = signature + "\n" + textwrap.indent(source, "    ")
    return drop_tests(source) + "\n"


def drop_tests(source):
    # Remove top-level asserts / prints / __main__ blocks so that only definitions remain.
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Assert, ast.Expr)) and not (
            isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant)
        ):
            continue
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            continue
        keep.append(node)
    try:
        return ast.unparse(ast.Module(body=keep, type_ignores=[]))
    except Exception:
        return source


ANSWER_RUNNER = """
import ast
import contextlib
import json
import sys

class Quiet:
    def write(self, text):
        return len(text)
    def flush(self):
        pass

def normalize(value):
    if type(value) in (list, tuple):
        return [normalize(item) for item in value]
    if type(value) in (set, frozenset):
        return sorted((normalize(item) for item in value),
                      key=lambda item: json.dumps(item, sort_keys=True))
    if type(value) is dict:
        return {key: normalize(item) for key, item in value.items()}
    return value

def run(payload):
    source, entry, args = payload
    namespace = {"__name__": "__submission__"}
    emit = sys.stdout.write
    dumps = json.dumps
    quiet = Quiet()
    outputs = []
    with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        exec(compile(source, "<submission>", "exec", dont_inherit=True), namespace)
        candidate = namespace[entry]
        for arg in args:
            outputs.append(normalize(candidate(*ast.literal_eval(arg))))
    emit(dumps(outputs, ensure_ascii=True, allow_nan=False))

run(json.loads(sys.argv[1]))
"""

SANDBOX_LIMITS = dict(deadline_s=10.0, fuel=3_000_000_000,
                      memory_bytes=512 * 1024 * 1024, output_bytes=512 * 1024)


def parse_outputs(result, inputs):
    """The output list of one sandbox run (exit_code, trapped, truncated, stdout), or None if it failed."""
    if result.exit_code != 0 or result.trapped or result.truncated:
        return None
    try:
        values = json.loads(result.stdout)
    except (ValueError, RecursionError):
        return None
    if type(values) is not list or len(values) != len(inputs):
        return None
    return values


def collect_outputs(source, entry, inputs):
    """Run one candidate on all inputs inside the WASI sandbox, in this process. Returns a list or None."""
    if not source:
        return None
    payload = json.dumps([source, entry, inputs], ensure_ascii=True)
    try:
        result = run_in_sandbox(["-c", ANSWER_RUNNER, payload], **SANDBOX_LIMITS)
    except Exception:
        return None
    return parse_outputs(result, inputs)


# The notebook runs the sandbox in a fresh Python process, never in the process that holds vLLM: vLLM replaces the
# SIGSEGV handler wasmtime relies on (when it is imported and when a model is loaded), and wasi_python then refuses
# every call in that process. The worker gets argv lists and limits, and returns the raw run results.
SANDBOX_WORKER = r"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from wasi_python import run

def one(job):
    argv, limits = job
    try:
        r = run(argv, **limits)
    except Exception as e:
        return dict(exit_code=None, trapped="refused: " + repr(e)[:300], truncated=False, stdout="")
    return dict(exit_code=r.exit_code, trapped=bool(r.trapped), truncated=bool(r.truncated),
                stdout=r.stdout.decode("latin-1"))

jobs = json.load(open(sys.argv[1]))
with ThreadPoolExecutor(int(sys.argv[3])) as pool:
    results = list(pool.map(one, jobs))
json.dump(results, open(sys.argv[2], "w"))
"""


def collect_outputs_batch(items, workers=8):
    """items: list of (source, entry, inputs). Runs them in a fresh worker process; returns a list or None for each."""
    import subprocess, sys, tempfile, types
    from pathlib import Path
    todo = [i for i, (src, _, _) in enumerate(items) if src]
    outs = [None] * len(items)
    if not todo:
        return outs
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "worker.py").write_text(SANDBOX_WORKER)
        jobs = [[["-c", ANSWER_RUNNER, json.dumps(list(items[i]), ensure_ascii=True)], SANDBOX_LIMITS] for i in todo]
        (d / "jobs.json").write_text(json.dumps(jobs))
        subprocess.run([sys.executable, "-I", str(d / "worker.py"), str(d / "jobs.json"), str(d / "results.json"),
                        str(workers)], check=True)
        results = json.loads((d / "results.json").read_text())
    refused = 0
    for i, r in zip(todo, results):
        refused += isinstance(r["trapped"], str) and r["trapped"].startswith("refused")
        r["stdout"] = r["stdout"].encode("latin-1")
        outs[i] = parse_outputs(types.SimpleNamespace(**r), items[i][2])
    if refused:
        print(f"sandbox: {refused} / {len(todo)} calls refused", flush=True)
    return outs


def canonical(values):
    # Key used to group candidates whose outputs agree (floats rounded to tolerate 1e-9 noise).
    def norm(v):
        if isinstance(v, bool) or v is None or isinstance(v, str):
            return v
        if isinstance(v, (int, float)):
            return round(float(v), 6)
        if isinstance(v, list):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        return v
    return json.dumps(norm(values), sort_keys=True)


def execute_candidates(tasks, workers=8):
    """tasks: list of (row, [(weight, source), ...]). Returns per task list of (weight, source, values)."""
    jobs = {}
    for row, cands in tasks:
        for _, src in cands:
            jobs[(row["task_id"], src)] = (src, row["entry_point"], row["inputs"])
    keys = list(jobs)
    outs = collect_outputs_batch([jobs[k] for k in keys], workers)
    cache = dict(zip(keys, outs))
    return [[(w, src, cache[(row["task_id"], src)]) for w, src in cands] for row, cands in tasks]


def vote(executed):
    """Pick the output vector supported by the largest total weight (first-seen wins ties)."""
    score = collections.OrderedDict()
    values_of = {}
    source_of = {}
    for w, src, values in executed:
        if values is None:
            continue
        key = canonical(values)
        score[key] = score.get(key, 0.0) + w
        values_of.setdefault(key, values)
        source_of.setdefault(key, src)
    if not score:
        return [], None, 0.0
    best = max(score, key=score.get)  # max keeps the first maximal key on ties
    total = sum(score.values())
    return values_of[best], source_of[best], score[best] / total


def inputs_from_asserts(row):
    """Turn dev/train asserts like `assert f(a, b) == c` into test-style input strings."""
    inputs = []
    for test in row["test_list"]:
        try:
            node = ast.parse(test).body[0]
        except SyntaxError:
            return None
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == row["entry_point"]]
        if not calls or calls[0].keywords:
            return None
        args = calls[0].args
        inputs.append("(" + "".join(ast.unparse(a) + ", " for a in args).rstrip(" ") + ")")
    return inputs


DEV_RUNNER = """
import json
import sys

source, imports, tests = json.loads(sys.argv[1])
namespace = {"__name__": "__submission__"}
for statement in imports:
    exec(compile(statement, "<dev-import>", "exec", dont_inherit=True), namespace)
exec(compile(source, "<submission>", "exec", dont_inherit=True), namespace)
for test in tests:
    exec(compile(test, "<dev-test>", "exec", dont_inherit=True), namespace)
"""


def passes_asserts(source, row):
    if not source:
        return False
    payload = json.dumps([source, row.get("test_imports", []), row["test_list"]])
    try:
        r = run_in_sandbox(["-c", DEV_RUNNER, payload], **SANDBOX_LIMITS)
    except Exception:
        return False
    return r.exit_code == 0 and not r.trapped and not r.truncated
