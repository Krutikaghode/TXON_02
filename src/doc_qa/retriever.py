"""Find the chunks most relevant to a question.

Two methods are available:

* ``tfidf`` (default): scikit-learn TF-IDF vectors over words and word pairs, ranked
  by cosine similarity to the question. If nothing scores above zero, it falls back
  to keyword search.
* ``keyword``: share of the question's key words that appear in the chunk, with a
  small bonus for repeated hits. Simple and easy to explain.
"""

from __future__ import annotations

import logging
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from doc_qa.models import Chunk, Match
from doc_qa.text import tokenize

logger = logging.getLogger("doc_qa")

METHODS = ("tfidf", "keyword")
DEFAULT_TOP_K = 3


class Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("There are no document chunks to search.")
        self.chunks = chunks
        self._chunk_tokens = [tokenize(c.text) for c in chunks]
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        if any(self._chunk_tokens):
            self._vectorizer = TfidfVectorizer(
                tokenizer=tokenize,
                lowercase=False,
                token_pattern=None,
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._matrix = self._vectorizer.fit_transform(c.text for c in chunks)

    def search(
        self, question: str, top_k: int = DEFAULT_TOP_K, method: str = "tfidf", min_score: float = 0.0
    ) -> list[Match]:
        """Return up to ``top_k`` chunks that score above ``min_score``, best first."""
        if method not in METHODS:
            raise ValueError(f"Unknown search method '{method}'. Choose one of: {', '.join(METHODS)}.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if method == "tfidf":
            matches = self._tfidf(question, top_k, min_score)
            if matches:
                return matches
            logger.debug("TF-IDF found nothing, falling back to keyword search")
        return self._keyword(question, top_k, min_score)

    def _tfidf(self, question: str, top_k: int, min_score: float) -> list[Match]:
        if self._vectorizer is None:
            return []
        query = self._vectorizer.transform([question])
        if query.nnz == 0:  # none of the question's words appear in the documents
            return []
        scores = linear_kernel(query, self._matrix).ravel()  # vectors are L2-normalised: cosine
        return self._top(scores.tolist(), top_k, min_score, "tfidf")

    def _keyword(self, question: str, top_k: int, min_score: float) -> list[Match]:
        terms = set(tokenize(question))
        if not terms:
            return []
        scores = []
        for tokens in self._chunk_tokens:
            counts = Counter(tokens)
            hits = [t for t in terms if counts[t]]
            if not hits:
                scores.append(0.0)
                continue
            coverage = len(hits) / len(terms)
            repeats = sum(min(counts[t], 3) - 1 for t in hits)  # mild bonus, capped per word
            scores.append(coverage + 0.05 * repeats)
        return self._top(scores, top_k, min_score, "keyword")

    def _top(self, scores: list[float], top_k: int, min_score: float, method: str) -> list[Match]:
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [
            Match(chunk=self.chunks[i], score=scores[i], method=method)
            for i in order[:top_k]
            if scores[i] > min_score
        ]
