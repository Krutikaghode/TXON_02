"""Retrieve relevant passages and ask the model to answer from them."""

from __future__ import annotations

import logging
import re

from doc_qa.models import Answer
from doc_qa.prompts import NOT_FOUND_ANSWER, build_messages
from doc_qa.providers.base import Provider
from doc_qa.retriever import DEFAULT_TOP_K, Retriever

logger = logging.getLogger("doc_qa")

MAX_QUESTION_CHARS = 1000

# Models sometimes paraphrase the "not found" sentence instead of copying it.
_NOT_FOUND_RE = re.compile(
    r"(could ?n[o']t|can ?n[o']t|unable to|did ?n[o']t|do ?n[o']t|does ?n[o']t) "
    r"(find|locate|see|contain|include|mention|provide|have)\b.*\b(answer|information|context|documents?)",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_reply(reply: str) -> str:
    """Strip reasoning blocks some models include, and surrounding whitespace."""
    return _REASONING_RE.sub("", reply).strip()


_NOT_FOUND_SENTENCE_RE = re.compile(re.escape(NOT_FOUND_ANSWER.rstrip(".")) + r"\.?", re.IGNORECASE)
_CITATION_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
# Fewer words than this left after removing the "not found" sentence is not an answer.
MIN_ANSWER_WORDS = 3


def is_not_found(reply: str) -> bool:
    return interpret_reply(reply)[0] is False


def interpret_reply(reply: str) -> tuple[bool, str]:
    """Return (found, answer text) for a model reply.

    Small models sometimes give the answer and then add the "not found" sentence
    anyway. That still counts as an answer: the sentence is removed and the rest kept.
    """
    text = " ".join(reply.split())
    rest = " ".join(_NOT_FOUND_SENTENCE_RE.sub(" ", text).split())
    if len(_CITATION_RE.sub("", rest).split()) < MIN_ANSWER_WORDS:
        return False, NOT_FOUND_ANSWER
    # Models sometimes paraphrase the sentence instead of copying it. Only short
    # replies count, so a real answer that mentions a gap is still an answer.
    if len(rest) <= 160 and _NOT_FOUND_RE.search(rest):
        return False, NOT_FOUND_ANSWER
    return True, rest if rest != text else reply.strip()


def answer_question(
    question: str,
    retriever: Retriever,
    provider: Provider,
    top_k: int = DEFAULT_TOP_K,
    method: str = "tfidf",
) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"The question is too long ({len(question)} characters, max {MAX_QUESTION_CHARS}).")

    matches = retriever.search(question, top_k=top_k, method=method)
    base = Answer(
        question=question, text=NOT_FOUND_ANSWER, found=False, provider=provider.name, model=provider.model
    )
    if not matches:
        # Nothing in the documents shares a word with the question, so there is no
        # context to answer from. Skip the model call.
        logger.debug("No matching passages, not calling the model")
        return base

    logger.debug("Top matches: %s", [(m.chunk.label, round(m.score, 3)) for m in matches])
    reply = clean_reply(provider.complete(build_messages(question, matches)))
    logger.debug("Model reply: %r", reply)
    found, text = interpret_reply(reply)
    if not found:
        base.matches = matches
        return base
    return Answer(
        question=question,
        text=text,
        found=True,
        matches=matches,
        provider=provider.name,
        model=provider.model,
    )
