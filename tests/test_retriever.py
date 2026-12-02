import pytest

from doc_qa.models import Chunk
from doc_qa.retriever import Retriever


def _chunks(*texts):
    return [Chunk(source="t.txt", index=i, line=i, text=t) for i, t in enumerate(texts, start=1)]


@pytest.mark.parametrize(
    "question, expected_source, expected_text",
    [
        ("How many days per week can I work from home?", "remote_work_policy.txt", "three days per week"),
        ("What is the hotel limit in Zurich?", "expense_policy.txt", "220 euros"),
        ("How long does a cartridge last with four cameras?", "product_faq.txt", "about 3 hours"),
        ("When are reimbursements paid?", "expense_policy.txt", "next monthly salary"),
        ("Which firmware version added PTP?", "product_faq.txt", "3.4"),
    ],
)
def test_tfidf_finds_the_right_paragraph(example_retriever, question, expected_source, expected_text):
    best = example_retriever.search(question, top_k=1)[0]
    assert best.chunk.source == expected_source
    assert expected_text in best.chunk.text
    assert best.method == "tfidf"


def test_results_are_sorted_and_limited(example_retriever):
    matches = example_retriever.search("euros per night hotel", top_k=3)
    assert 1 <= len(matches) <= 3
    scores = [m.score for m in matches]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_unrelated_question_returns_nothing(example_retriever):
    assert example_retriever.search("What is the capital of France?") == []
    assert example_retriever.search("Who is it?") == []  # only stop words


def test_keyword_method():
    retriever = Retriever(_chunks("Dogs are welcome on Fridays.", "Cats stay home. Cats sleep a lot."))
    matches = retriever.search("Are cats allowed?", method="keyword")
    assert [m.chunk.index for m in matches] == [2]
    assert matches[0].method == "keyword"
    # Half the key words match ("cat"), plus a bonus for the repeat.
    assert matches[0].score == pytest.approx(0.5 + 0.05)


def test_keyword_scores_by_coverage():
    retriever = Retriever(_chunks("parking garage hours", "parking only", "nothing relevant"))
    matches = retriever.search("parking garage", method="keyword", top_k=5)
    assert [m.chunk.index for m in matches] == [1, 2]


def test_tfidf_falls_back_to_keyword(monkeypatch):
    retriever = Retriever(_chunks("Parking opens at seven.", "Lunch is at noon."))
    monkeypatch.setattr(retriever, "_tfidf", lambda *args: [])
    matches = retriever.search("parking")
    assert matches[0].method == "keyword"
    assert matches[0].chunk.index == 1


def test_min_score_filters(example_retriever):
    # The keyword fallback scores 1.0 here, so this threshold removes every match.
    assert example_retriever.search("hotel", min_score=1.5) == []


def test_documents_with_only_stop_words():
    retriever = Retriever(_chunks("It is what it is.", "And so on."))
    assert retriever.search("what is it") == []


@pytest.mark.parametrize("kwargs, match", [({"method": "bm25"}, "Unknown search"), ({"top_k": 0}, "top_k")])
def test_invalid_arguments(example_retriever, kwargs, match):
    with pytest.raises(ValueError, match=match):
        example_retriever.search("hotel", **kwargs)


def test_no_chunks():
    with pytest.raises(ValueError, match="no document chunks"):
        Retriever([])
