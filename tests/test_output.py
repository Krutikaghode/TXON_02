import json

import pytest

from doc_qa.models import Answer, Chunk, Match
from doc_qa.output import format_answer, format_matches, write_answers


@pytest.fixture
def answer():
    chunk = Chunk(source="a.txt", index=1, line=3, text="Dogs are allowed on Fridays.")
    return Answer(
        question="Are dogs allowed?",
        text="Yes, on Fridays [1].",
        found=True,
        matches=[Match(chunk=chunk, score=0.4567, method="tfidf")],
        provider="fake",
        model="fake-model",
    )


def test_format_answer(answer):
    text = format_answer(answer)
    assert "ANSWER\n------\nYes, on Fridays [1]." in text
    assert "[1] a.txt:3  (score 0.46, tfidf)" in text
    assert "(provider: fake, model: fake-model)" in text


def test_format_answer_with_context(answer):
    assert "      Dogs are allowed on Fridays." in format_answer(answer, show_context=True)


def test_not_found_without_matches_has_no_sources():
    text = format_answer(Answer(question="q", text="Not found.", found=False))
    assert "SOURCES" not in text
    assert "provider" not in text


def test_format_matches_empty():
    assert format_matches([]) == "No matching passages.\n"


def test_write_json(tmp_path, answer):
    path = write_answers([answer], tmp_path / "out" / "answers.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[0]["answer"] == "Yes, on Fridays [1]."
    assert data[0]["sources"][0] == {
        "source": "a.txt",
        "index": 1,
        "line": 3,
        "text": "Dogs are allowed on Fridays.",
        "score": 0.4567,
        "method": "tfidf",
    }


def test_write_markdown_and_text(tmp_path, answer):
    md = write_answers([answer], tmp_path / "a.md").read_text(encoding="utf-8")
    assert md.startswith("## Are dogs allowed?\n\nYes, on Fridays [1].")
    assert "1. `a.txt:3` (score 0.46)" in md
    txt = write_answers([answer], tmp_path / "a.txt").read_text(encoding="utf-8")
    assert txt.startswith("Q: Are dogs allowed?")


def test_write_unsupported(tmp_path, answer):
    with pytest.raises(ValueError, match="Unsupported"):
        write_answers([answer], tmp_path / "a.csv")
