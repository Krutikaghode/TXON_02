"""Prompts that keep the model's answer grounded in the retrieved text."""

from __future__ import annotations

from doc_qa.models import Match

NOT_FOUND_ANSWER = "I could not find the answer in the provided documents."

# The answer-first wording matters for small local models: when the "not found"
# sentence is the most prominent instruction, they tend to reply with it even when
# the first passage answers the question.
SYSTEM_PROMPT = f"""You answer questions about a set of documents using the numbered context passages.

- Answer directly in one to four sentences, using only facts from the passages. Do not use outside knowledge.
- Cite the passage number for each fact in square brackets, for example [1].
- If the passages answer only part of the question, answer that part and say what is missing.
- Only if no passage contains information that answers the question, reply with this sentence alone:
  {NOT_FOUND_ANSWER}"""

USER_PROMPT_TEMPLATE = """Context passages:

{context}

Question: {question}

Read the passages and answer the question using them. Start with the answer itself."""

# Keeps the prompt within the context window of small local models.
MAX_CONTEXT_CHARS = 6000


def format_context(matches: list[Match], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Number the passages so the model can cite them as [1], [2], ..."""
    blocks: list[str] = []
    used = 0
    for number, match in enumerate(matches, start=1):
        text = match.chunk.text
        room = max_chars - used
        if room <= 0:
            break
        if len(text) > room:
            text = text[:room].rsplit(" ", 1)[0] + " ..."
        block = f"[{number}] (from {match.chunk.label})\n{text}"
        blocks.append(block)
        used += len(text)
    return "\n\n".join(blocks)


def build_messages(question: str, matches: list[Match]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                context=format_context(matches), question=question.strip()
            ),
        },
    ]
