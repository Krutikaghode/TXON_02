"""Prompts that keep the model's answer grounded in the retrieved text."""

from __future__ import annotations

from doc_qa.models import Match

NOT_FOUND_ANSWER = "I could not find the answer in the provided documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the context passages given to you.

Rules:
- Use only facts stated in the context. Do not use outside knowledge and do not guess.
- If the context does not contain the answer, reply with exactly this sentence and nothing else:
  {NOT_FOUND_ANSWER}
- If the context only partly answers the question, answer that part and say what is missing.
- Keep the answer short: one to four sentences, or a short list when the question asks for several items.
- After each fact, cite the passage it came from with its number in square brackets, for example [1]."""

USER_PROMPT_TEMPLATE = """Context:
{context}

Question: {question}

Answer using only the context above."""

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
