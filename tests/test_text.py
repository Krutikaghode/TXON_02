import pytest

from doc_qa.text import stem, tokenize


@pytest.mark.parametrize(
    "words",
    [
        ("reimburse", "reimbursed", "reimbursement", "reimbursements"),
        ("expense", "expenses"),
        ("policy", "policies"),
        ("work", "working", "worked", "works"),
        ("camera", "cameras"),
    ],
)
def test_word_forms_share_a_stem(words):
    assert len({stem(w) for w in words}) == 1


@pytest.mark.parametrize("word", ["class", "status", "analysis", "use", "day"])
def test_short_or_special_words_kept(word):
    assert stem(word) in (word, word.rstrip("e"))


def test_tokenize_drops_stop_and_question_words():
    assert tokenize("How many days can I work from home?") == ["day", "work", "home"]


def test_tokenize_keeps_numbers_and_versions():
    assert tokenize("Firmware 3.4 needs 9 to 32 volts") == ["firmwar", "3.4", "9", "32", "volt"]
