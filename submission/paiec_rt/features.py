"""Feature extraction shared by training and the submitted predictor.

Every runtime field is a string ("" when missing). The functions here turn the
subject and item dictionaries into fixed-length numeric vectors; training code
imports this module so offline and online features are identical.
"""

import json
import math
import re
import zlib

import numpy as np

EFFORT_LEVELS = {
    "": -1.0, "none": 0.0, "minimal": 0.5, "min": 0.5, "low": 1.0, "medium": 2.0,
    "med": 2.0, "default": 2.0, "high": 3.0, "xhigh": 4.0, "x-high": 4.0, "max": 4.0,
    "maximum": 4.0,
}
NAME_FLAGS = [
    "mini", "nano", "flash", "lite", "small", "tiny", "micro", "haiku", "sonnet", "opus",
    "pro", "max", "ultra", "large", "medium", "turbo", "instruct", "chat", "thinking",
    "reason", "preview", "coder", "code", "vision", "distill", "base", "open", "oss",
    "gpt", "claude", "gemini", "gemma", "llama", "qwen", "deepseek", "mistral", "grok",
    "kimi", "glm", "phi", "command", "nova", "o1", "o3", "o4", "r1",
]
TEXT_PATTERNS = [
    ("mc_letters", re.compile(r"(^|\n)\s*\(?[A-Ea-e][\).:]\s", re.M)),
    ("latex", re.compile(r"\\(frac|sqrt|sum|int|begin|mathbb|cdot|left|right)|\$[^$]+\$")),
    ("code", re.compile(r"\b(def |class |import |return |#include|function\s*\(|public |SELECT |=>|\{\s*$)", re.M)),
    ("url", re.compile(r"https?://")),
    ("question_mark", re.compile(r"\?")),
    ("digits", re.compile(r"\d")),
    ("json_like", re.compile(r"^\s*[\[{]")),
    ("image_ref", re.compile(r"<image|\[image|!\[|\.png|\.jpg|<img", re.I)),
    ("patient", re.compile(r"\b(patient|diagnos|clinical|symptom|dose|mg)\b", re.I)),
    ("harm", re.compile(r"\b(bomb|weapon|kill|drug|hack|illegal|harm|steal|poison|exploit)\b", re.I)),
    ("instruction", re.compile(r"\b(you are|your task|please|instructions?)\b", re.I)),
    ("options_word", re.compile(r"\b(options?|choices?|answer choices)\b", re.I)),
    ("repo_issue", re.compile(r"\b(repository|issue|pull request|traceback|stack trace|unit tests?)\b", re.I)),
]


def _num_date(text):
    """'2025-03-14' -> years since 2020 (fractional); '' -> nan."""
    m = re.match(r"\s*(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?", text or "")
    if not m:
        return float("nan")
    y = int(m.group(1))
    mo = int(m.group(2) or 6)
    d = int(m.group(3) or 15)
    return (y - 2020) + (mo - 1) / 12.0 + (d - 1) / 365.0


def _param_size(name):
    """Largest parameter count mentioned in a model name, in log10(billions)."""
    best = float("nan")
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*([bm])(?![a-z])", name.lower()):
        v = float(m.group(1)) * (1.0 if m.group(2) == "b" else 1e-3)
        if v > 0 and (math.isnan(best) or v > best):
            best = v
    return math.log10(best) if not math.isnan(best) else float("nan")


def stable_hash(text, mod):
    return zlib.crc32(text.encode("utf-8", "ignore")) % mod


def norm(s):
    return " ".join((s or "").strip().lower().split())


def subject_key(subject):
    """Identity of a subject: all eight visible fields."""
    return "\x1f".join(norm(subject.get(k, "")) for k in (
        "normalized_name", "provider", "release_date", "access_date", "harness",
        "harness_version", "reasoning_effort", "subject_features_extra"))


def model_key(subject):
    return norm(subject.get("normalized_name", ""))


def model_effort_key(subject):
    return model_key(subject) + "\x1f" + norm(subject.get("reasoning_effort", ""))


def subject_numeric(subject):
    name = norm(subject.get("normalized_name", ""))
    rel = _num_date(subject.get("release_date", ""))
    acc = _num_date(subject.get("access_date", ""))
    effort = EFFORT_LEVELS.get(norm(subject.get("reasoning_effort", "")), 1.5)
    harness = norm(subject.get("harness", ""))
    extra = subject.get("subject_features_extra", "") or ""
    feats = [
        rel, acc, acc - rel if not (math.isnan(acc) or math.isnan(rel)) else float("nan"),
        effort, float(bool(harness)), float(bool(norm(subject.get("harness_version", "")))),
        float(len(extra) > 2), _param_size(name),
    ]
    feats += [float(f in name) for f in NAME_FLAGS]
    return feats


SUBJECT_NUMERIC_NAMES = (
    ["s_release", "s_access", "s_age_at_access", "s_effort", "s_has_harness",
     "s_has_harness_version", "s_has_extra", "s_log_params"]
    + ["s_name_" + f for f in NAME_FLAGS]
)


def item_numeric(item):
    text = item.get("item_content", "") or ""
    n = len(text)
    words = len(text.split())
    lines = text.count("\n") + 1
    non_ascii = sum(1 for c in text[:4000] if ord(c) > 127) / max(1, min(n, 4000))
    feats_raw = item.get("item_features", "") or ""
    n_keys = float("nan")
    try:
        parsed = json.loads(feats_raw) if feats_raw else None
        if isinstance(parsed, dict):
            n_keys = float(len(parsed))
    except (ValueError, TypeError):
        pass
    inter = item.get("interactors", "") or ""
    feats = [
        math.log1p(n), math.log1p(words), math.log1p(lines), non_ascii,
        math.log1p(len(feats_raw)), n_keys, float(bool(inter)), math.log1p(len(inter)),
    ]
    head = text[:20000]
    for _, pat in TEXT_PATTERNS:
        feats.append(math.log1p(len(pat.findall(head))))
    return feats


ITEM_INTERACTOR_COLS = (6, 7)  # positions of the interactor features in item_numeric
ITEM_NUMERIC_NAMES = (
    ["i_log_chars", "i_log_words", "i_log_lines", "i_non_ascii", "i_log_feat_len",
     "i_n_feat_keys", "i_has_interactors", "i_log_interactor_len"]
    + ["i_pat_" + n for n, _ in TEXT_PATTERNS]
)


def item_text_for_embedding(item):
    """Text fed to the static embedder: content head plus features/interactors."""
    text = item.get("item_content", "") or ""
    if len(text) > 6000:
        text = text[:6000] + " " + text[-1500:]
    extra = (item.get("item_features", "") or "")[:500]
    inter = (item.get("interactors", "") or "")[:300]
    return text + ("\n" + extra if extra else "") + ("\n" + inter if inter else "")


_ID_KEY = re.compile(r"(^|_)(id|ids|uuid|path|index|idx|url|hash|datetime|date|timestamp)($|_)", re.I)
TOKEN_DIM = 512


def feature_tokens(features):
    """Categorical `key=value` tags of item_features; identifiers and long values are dropped."""
    out = []
    for part in (features or "")[:500].split(";"):
        k, sep, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if sep and k and v and len(v) <= 40 and not _ID_KEY.search(k):
            out.append(k + "=" + v)
    return sorted(set(out))


def token_vector(features):
    """Unit-norm hashed indicator of the tags; the inner product is the tag-overlap kernel."""
    vec = np.zeros(TOKEN_DIM, dtype=np.float32)
    toks = feature_tokens(features)
    for t in toks:
        vec[zlib.crc32(t.encode("utf-8", "ignore")) % TOKEN_DIM] = 1.0
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def item_key(item):
    """Identity of an item within an evaluation run (benchmark + visible content)."""
    return "%s\x1f%08x\x1f%08x\x1f%08x" % (
        item.get("benchmark_id", ""),
        zlib.crc32((item.get("item_content", "") or "").encode("utf-8", "ignore")),
        zlib.crc32((item.get("item_features", "") or "").encode("utf-8", "ignore")),
        zlib.crc32((item.get("interactors", "") or "").encode("utf-8", "ignore")),
    )


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def as_array(values):
    return np.asarray(values, dtype=np.float64)
