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


def is_not_found(reply: str) -> bool:
    text = " ".join(reply.split())
    if NOT_FOUND_ANSWER.lower().rstrip(".") in text.lower():
        return True
    # Only treat short replies as "not found", so a real answer that mentions a gap still counts.
    return len(text) <= 160 and bool(_NOT_FOUND_RE.search(text))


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
    if not reply or is_not_found(reply):
        base.matches = matches
        return base
    return Answer(
        question=question,
        text=reply,
        found=True,
        matches=matches,
        provider=provider.name,
        model=provider.model,
    )
