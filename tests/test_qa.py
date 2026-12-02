import pytest

from doc_qa.prompts import NOT_FOUND_ANSWER
from doc_qa.qa import answer_question, clean_reply, interpret_reply, is_not_found
from tests.conftest import FakeProvider


def test_answer_uses_top_matches(example_retriever, fake_provider):
    answer = answer_question("How many days per week can I work remotely?", example_retriever, fake_provider)
    assert answer.found
    assert answer.text == fake_provider.reply
    assert answer.provider == "fake"
    assert answer.model == "fake-model"
    assert 1 <= len(answer.matches) <= 3
    prompt = fake_provider.calls[0][1]["content"]
    assert "three days per week" in prompt
    assert "Question: How many days per week can I work remotely?" in prompt


def test_top_k_is_passed_on(example_retriever, fake_provider):
    answer = answer_question("euros", example_retriever, fake_provider, top_k=1)
    assert len(answer.matches) == 1


def test_no_matches_skips_the_model(example_retriever, fake_provider):
    answer = answer_question("What is the capital of France?", example_retriever, fake_provider)
    assert not answer.found
    assert answer.text == NOT_FOUND_ANSWER
    assert answer.matches == []
    assert fake_provider.calls == []


@pytest.mark.parametrize(
    "reply",
    [
        NOT_FOUND_ANSWER,
        "I could not find the answer in the provided documents",
        "The documents don't contain information about the CEO.",
        "I couldn't find that information in the context.",
    ],
)
def test_model_says_not_found(example_retriever, reply):
    provider = FakeProvider(reply)
    answer = answer_question("Who approves hotel bookings?", example_retriever, provider)
    assert not answer.found
    assert answer.text == NOT_FOUND_ANSWER
    assert answer.matches  # the passages that were checked are still shown


def test_long_answer_mentioning_a_gap_still_counts():
    reply = (
        "Hotels may cost up to 150 euros per night, or 220 euros in London, Paris, New York and Zurich [1]. "
        "The documents don't mention who approves the booking."
    )
    assert not is_not_found(reply)


def test_reasoning_is_removed():
    assert clean_reply("<think>let me see</think>\n Three days [1]. ") == "Three days [1]."


@pytest.mark.parametrize("question, match", [("   ", "empty"), ("x" * 1001, "too long")])
def test_invalid_question(example_retriever, fake_provider, question, match):
    with pytest.raises(ValueError, match=match):
        answer_question(question, example_retriever, fake_provider)


def test_answer_followed_by_not_found_sentence_still_counts(example_retriever):
    # Seen with Qwen2.5-0.5B-Instruct: the right answer, then the "not found" sentence copied from
    # the prompt. Before the fix the whole reply was treated as "not found".
    provider = FakeProvider(f"Employees may work remotely up to three days per week [1]. {NOT_FOUND_ANSWER}")
    answer = answer_question("How many days can I work remotely?", example_retriever, provider)
    assert answer.found
    assert answer.text == "Employees may work remotely up to three days per week [1]."
    assert answer.matches[0].chunk.label == "remote_work_policy.txt:3"


def test_local_prompt_puts_the_answering_passage_first(example_retriever, fake_provider):
    answer_question("How many days can I work remotely?", example_retriever, fake_provider)
    user = fake_provider.calls[0][1]["content"]
    first = user.index("[1] (from remote_work_policy.txt:3)")
    assert "three days per week" in user[first : first + 200]


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("Three days per week [1].", (True, "Three days per week [1].")),
        (f"{NOT_FOUND_ANSWER} [1]", (False, NOT_FOUND_ANSWER)),
        (f"[1] {NOT_FOUND_ANSWER.upper()}", (False, NOT_FOUND_ANSWER)),
        ("", (False, NOT_FOUND_ANSWER)),
        (
            f"{NOT_FOUND_ANSWER} However, passage [2] says up to 20 days abroad per year.",
            (True, "However, passage [2] says up to 20 days abroad per year."),
        ),
    ],
)
def test_interpret_reply(reply, expected):
    assert interpret_reply(reply) == expected
