"""Static text embeddings (Model2Vec potion-base-8M) in pure Python + numpy.

The scoring sandbox installs no extra packages, so this module reimplements the
BERT uncased WordPiece tokenizer used by potion-base-8M (bge-base-en-v1.5
vocabulary) and mean-pools the static token vectors. The same code computes
features for training and at runtime, so the two always agree.
"""

import os
import unicodedata

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WORD_CHARS = 100
MAX_TOKENS = 4096


def _is_punct(ch):
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp):
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


def basic_tokenize(text):
    """BertNormalizer(lowercase, strip accents, CJK split) + BertPreTokenizer."""
    out = []
    for ch in text:
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD:
            continue
        cat = unicodedata.category(ch)
        if ch in "\t\n\r" or cat == "Zs":
            out.append(" ")
        elif cat in ("Cc", "Cf"):
            continue
        elif _is_cjk(cp):
            out.append(" " + ch + " ")
        else:
            out.append(ch)
    text = unicodedata.normalize("NFD", "".join(out).lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    tokens = []
    for word in text.split():
        cur = []
        for ch in word:
            if _is_punct(ch):
                if cur:
                    tokens.append("".join(cur))
                    cur = []
                tokens.append(ch)
            else:
                cur.append(ch)
        if cur:
            tokens.append("".join(cur))
    return tokens


class StaticEmbedder:
    def __init__(self, directory=None):
        directory = directory or os.path.join(_HERE, "..", "artifacts", "potion")
        with open(os.path.join(directory, "vocab.txt"), encoding="utf-8") as f:
            self.vocab = {line.rstrip("\n"): i for i, line in enumerate(f)}
        self.vectors = np.load(os.path.join(directory, "embeddings.npy")).astype(np.float32)
        self.unk = self.vocab.get("[UNK]")
        self.dim = self.vectors.shape[1]
        self._word_cache = {}

    def _wordpiece(self, word):
        hit = self._word_cache.get(word)
        if hit is not None:
            return hit
        if len(word) > MAX_WORD_CHARS:
            ids = []
        else:
            ids, start = [], 0
            while start < len(word):
                end, cur = len(word), None
                while start < end:
                    piece = word[start:end] if start == 0 else "##" + word[start:end]
                    if piece in self.vocab:
                        cur = self.vocab[piece]
                        break
                    end -= 1
                if cur is None:
                    ids = []  # whole word becomes [UNK]; dropped like Model2Vec
                    break
                ids.append(cur)
                start = end
        if len(self._word_cache) < 200000:
            self._word_cache[word] = ids
        return ids

    def token_ids(self, text, max_tokens=MAX_TOKENS):
        ids = []
        for word in basic_tokenize(text):
            ids.extend(self._wordpiece(word))
            if len(ids) >= max_tokens:
                return ids[:max_tokens]
        return ids

    def embed(self, text):
        ids = self.token_ids(text or "")
        if not ids:
            return np.zeros(self.dim, dtype=np.float32)
        v = self.vectors[ids].mean(axis=0)
        n = float(np.linalg.norm(v))
        return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)
