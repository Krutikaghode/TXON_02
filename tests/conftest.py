from __future__ import annotations

from pathlib import Path

import pytest

from doc_qa.loader import load_documents
from doc_qa.providers.base import Provider
from doc_qa.retriever import Retriever

EXAMPLE_DOCS = Path(__file__).resolve().parent.parent / "examples" / "docs"


class FakeProvider(Provider):
    """Provider that returns canned replies instead of calling an API."""

    name = "fake"
    api_key_env = "FAKE_KEY"
    default_model = "fake-model"

    def __init__(self, reply: str = "Employees may work remotely up to three days per week [1].") -> None:
        super().__init__(api_key="test-key")
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, temperature=0.0, max_tokens=400):
        self.calls.append(messages)
        return self.reply


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def docs_dir(tmp_path) -> Path:
    (tmp_path / "pets.txt").write_text(
        "Pet Policy\n\n"
        "Dogs are allowed in the office on Fridays.\nThey must stay on a lead.\n\n"
        "Cats are not allowed because of allergies.\n",
        encoding="utf-8",
    )
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "parking.txt").write_text(
        "The parking garage opens at 7:00 and closes at 21:00.\n\nBicycles can be parked in the basement.\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.md").write_text("Ignored because it is not a .txt file.", encoding="utf-8")
    return tmp_path


@pytest.fixture
def example_retriever() -> Retriever:
    return Retriever(load_documents(EXAMPLE_DOCS))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("HF_TOKEN", "HF_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL", "LOCAL_MODEL"):
        monkeypatch.delenv(var, raising=False)
