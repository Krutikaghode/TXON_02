"""Tokenizing shared by the TF-IDF and keyword search."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD_RE = re.compile(r"[a-z0-9]+(?:['.-][a-z0-9]+)*")
# Question words carry no meaning for search ("how many days..." should match on "days").
_EXTRA_STOP_WORDS = frozenset(
    ["does", "did", "doing", "can", "could", "would", "should", "shall", "may", "need", "needs", "want"]
)
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | _EXTRA_STOP_WORDS
# (suffix, minimum word length) checked in order; the first that fits is removed.
_SUFFIXES = (("ments", 10), ("ment", 9), ("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4))


def stem(word: str) -> str:
    """Very small suffix stripper so that "reimbursed", "reimbursement" and "reimburse" match.

    It is deliberately simple and predictable. A full stemmer would need another
    dependency and is not needed for short documents.
    """
    word = _strip_suffix(word)
    # Drop a final "e" so "expense" and "expenses" (-> "expense") end up the same.
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def _strip_suffix(word: str) -> str:
    for suffix, min_len in _SUFFIXES:
        if not word.endswith(suffix) or len(word) < min_len:
            continue
        if suffix == "ies":
            return word[:-3] + "y"
        if suffix == "es" and not word.endswith(("ches", "shes", "sses", "xes", "zes")):
            return word[:-1]  # "expenses" -> "expense", "boxes" falls through to "box"
        if suffix == "s" and word.endswith(("ss", "us", "is")):
            return word
        return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, drop stop words, and stem."""
    words = (w.strip("'.-") for w in _WORD_RE.findall(text.lower()))
    return [stem(w) for w in words if w and w not in STOP_WORDS and (len(w) > 1 or w.isdigit())]
