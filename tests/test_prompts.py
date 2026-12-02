from doc_qa.models import Chunk, Match
from doc_qa.prompts import NOT_FOUND_ANSWER, SYSTEM_PROMPT, build_messages, format_context


def _match(text, source="a.txt", line=3):
    return Match(chunk=Chunk(source=source, index=1, line=line, text=text), score=0.5, method="tfidf")


def test_system_prompt_requires_grounding():
    assert "using only facts from the passages" in SYSTEM_PROMPT
    assert "Do not use outside knowledge" in SYSTEM_PROMPT
    assert NOT_FOUND_ANSWER in SYSTEM_PROMPT
    assert "[1]" in SYSTEM_PROMPT


def test_not_found_is_the_last_resort():
    # Small models copied the "not found" sentence when it led the prompt, so the
    # instruction to answer comes first and "not found" is the conditional last rule.
    assert SYSTEM_PROMPT.index("Answer directly") < SYSTEM_PROMPT.index(NOT_FOUND_ANSWER)
    assert "Only if no passage contains information" in SYSTEM_PROMPT
    assert SYSTEM_PROMPT.rstrip().endswith(NOT_FOUND_ANSWER)


def test_context_is_numbered_with_sources():
    context = format_context([_match("First."), _match("Second.", source="b.txt", line=7)])
    assert context == "[1] (from a.txt:3)\nFirst.\n\n[2] (from b.txt:7)\nSecond."


def test_context_is_truncated():
    context = format_context([_match("word " * 100), _match("never shown")], max_chars=50)
    assert context.endswith(" ...")
    assert "never shown" not in context
    assert len(context) < 100


def test_build_messages():
    messages = build_messages("  Where is it?  ", [_match("It is here.")])
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "[1] (from a.txt:3)\nIt is here." in user
    assert "Question: Where is it?\n" in user
    assert user.rstrip().endswith("Start with the answer itself.")
