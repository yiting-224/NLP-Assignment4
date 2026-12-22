"""LLM-as-judge re-ranking of execution clusters (inference only, no extra data).

After execution-based voting, the candidates of a task fall into clusters with identical output vectors.
When the vote is not decisive, a reasoning ("thinking") model is shown the task description, the concrete
calls, and the top clusters (representative code + its outputs), and asked which candidate is correct.
The candidate order is rotated across the judge samples to cancel position bias.
(Code written with the help of Claude, a generative AI assistant; see report Q5.)
"""
import json
import re

LETTERS = "ABCD"
JUDGE_K = 4            # at most this many clusters are shown to the judge
JUDGE_SAMPLES = 4      # judge samples per task (each with a different candidate order)
JUDGE_MAX_CONF = 0.9   # only tasks whose vote share is below this are judged
MAX_OUT_CHARS = 400    # long outputs are truncated in the prompt
MAX_CODE_LINES = 60

JUDGE_SYSTEM = (
    "You are a meticulous Python expert who reviews candidate solutions to programming tasks. "
    "The task description is the specification: decide which candidate returns the correct value for every "
    "listed call according to the description, computing the expected results yourself when needed. "
    "Pay attention to exact formats (types, ordering, capitalisation, tuple vs list, rounding) when the "
    "description specifies them. End your answer with a final line of the form `ANSWER: <letter>`."
)


def clusters_of(executed, canonical):
    """executed: list of (weight, src, values). Returns [(key, score, src, values)] sorted by score (desc)."""
    score, first, best = {}, {}, {}
    for w, src, values in executed:
        if values is None:
            continue
        key = canonical(values)
        score[key] = score.get(key, 0.0) + w
        first.setdefault(key, values)
        if key not in best or w > best[key][0]:
            best[key] = (w, src)
    keys = sorted(score, key=lambda k: -score[k])   # stable: ties keep first-seen order
    real = [k for k in keys if any(v is not None for v in first[k])]
    if real:   # a candidate that returns None for every call almost never matches a "return ..." spec
        keys = real
    return [(k, score[k], best[k][1], first[k]) for k in keys]


def needs_judge(clusters):
    if len(clusters) < 2:
        return False
    total = sum(c[1] for c in clusters)
    return clusters[0][1] / total < JUDGE_MAX_CONF


def _short(value):
    s = json.dumps(value, ensure_ascii=False)
    return s if len(s) <= MAX_OUT_CHARS else s[:MAX_OUT_CHARS] + " ...(truncated)"


def _code(src):
    lines = src.strip().splitlines()
    if len(lines) > MAX_CODE_LINES:
        lines = lines[:MAX_CODE_LINES] + ["# ...(truncated)"]
    return "\n".join(lines)


def _call(entry, inp):
    inp = inp.strip()
    return entry + (inp[:-2] + ")" if inp.endswith(",)") else inp)


def judge_messages(row, shown):
    """shown: list of (src, values) in display order."""
    parts = [row["prompt"].rstrip(), "",
             f"{len(shown)} candidate implementations disagree on some of these calls:"]
    parts += ["  " + _call(row["entry_point"], inp) for inp in row["inputs"]]
    for letter, (src, values) in zip(LETTERS, shown):
        parts += ["", f"### Candidate {letter}", "```python", _code(src), "```", "Return values (as JSON):"]
        parts += [f"  {_call(row['entry_point'], inp)} -> {_short(v)}" for inp, v in zip(row["inputs"], values)]
    parts += ["", "Which candidate returns the correct values for all calls, according to the task description? "
                  "If none is fully correct, choose the one closest to correct. "
                  "End with `ANSWER: <letter>`."]
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


def judge_items(row, clusters):
    """Prompts for one task: JUDGE_SAMPLES rotations of the top clusters. Returns list of (messages, order)
    where order[j] = index into clusters of the candidate shown with letter j."""
    top = clusters[:JUDGE_K]
    items = []
    for s in range(JUDGE_SAMPLES):
        r = s % len(top)
        order = list(range(len(top)))[r:] + list(range(len(top)))[:r]
        if s >= len(top) and len(top) > 1:       # second pass: reversed rotations
            order = order[::-1]
        items.append((judge_messages(row, [(top[i][2], top[i][3]) for i in order]), order))
    return items


ANSWER_RE = re.compile(r"ANSWER\s*[:：]\s*\**\s*\(?([A-D])\b")


def parse_choice(text, order):
    """Map a judge completion back to a cluster index (or None)."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    m = ANSWER_RE.findall(text)
    if not m:
        return None
    j = LETTERS.index(m[-1])
    return order[j] if j < len(order) else None


def rerank(clusters, choices, lam):
    """Final pick: vote share + lam * judge share. choices: list of cluster indices (None = unparsable)."""
    total = sum(c[1] for c in clusters)
    valid = [c for c in choices if c is not None]
    best, best_s = 0, -1.0
    for i, c in enumerate(clusters):
        s = c[1] / total + (lam * valid.count(i) / len(valid) if valid else 0.0)
        if s > best_s + 1e-12:
            best, best_s = i, s
    return best
