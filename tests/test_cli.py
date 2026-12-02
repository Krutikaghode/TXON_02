import json

import pytest

from doc_qa import cli
from doc_qa.providers import ProviderError
from tests.conftest import EXAMPLE_DOCS, FakeProvider


@pytest.fixture
def fake(monkeypatch):
    provider = FakeProvider()
    monkeypatch.setattr(cli, "get_provider", lambda name, model=None: provider)
    return provider


def run(*args):
    return cli.main(["-d", str(EXAMPLE_DOCS), *args])


def test_answers_question(fake, capsys):
    assert run("-q", "How many remote days per week?") == 0
    out, err = capsys.readouterr()
    assert "ANSWER" in out
    assert fake.reply in out
    assert "remote_work_policy.txt" in out
    assert "Loaded 16 paragraphs from 3 file(s)." in err


def test_several_questions_and_json_output(fake, tmp_path, capsys):
    path = tmp_path / "answers.json"
    assert run("-q", "hotel limit", "-q", "capital of France", "-o", str(path)) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [a["found"] for a in data] == [True, False]
    assert len(fake.calls) == 1  # the unrelated question never reaches the model


def test_search_only_does_not_need_a_provider(monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_provider", lambda *a, **k: pytest.fail("provider created"))
    assert run("-s", "-q", "hotel Zurich", "-k", "1") == 0
    out = capsys.readouterr().out
    assert "[1] expense_policy.txt:7" in out
    assert "[2]" not in out


def test_interactive_questions_from_stdin(fake, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("hotel limit\n\nwarranty\nexit\nignored\n"))
    assert run() == 0
    assert len(fake.calls) == 2


def test_line_split_and_keyword_method(fake, capsys):
    assert run("--split", "line", "--method", "keyword", "-q", "warranty period", "-c") == 0
    out = capsys.readouterr().out
    assert "keyword" in out
    assert "The warranty period is two years from delivery." in out


def test_provider_error_is_reported(monkeypatch, capsys):
    def boom(name, model=None):
        raise ProviderError("No API key for huggingface.")

    monkeypatch.setattr(cli, "get_provider", boom)
    assert run("-q", "hotel") == 1
    assert "Error: No API key for huggingface." in capsys.readouterr().err


@pytest.mark.parametrize(
    "args, message",
    [
        (["-q", "x", "-k", "0"], "--top-k"),
        (["-q", "x", "-o", "a.csv"], "--output"),
    ],
)
def test_bad_arguments(fake, capsys, args, message):
    assert run(*args) == 1
    assert message in capsys.readouterr().err


def test_missing_folder(capsys):
    assert cli.main(["-d", "does/not/exist", "-q", "x"]) == 1
    assert "No such file or folder" in capsys.readouterr().err


def test_real_provider_lookup_without_key(capsys):
    assert run("-q", "hotel", "-p", "openai") == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_verbose_only_enables_app_logs(fake, monkeypatch):
    import logging

    monkeypatch.setattr(logging.getLogger("doc_qa"), "level", logging.NOTSET)
    assert run("-q", "hotel", "-v") == 0
    assert logging.getLogger("doc_qa").isEnabledFor(logging.DEBUG)
    assert not logging.getLogger("httpcore").isEnabledFor(logging.DEBUG)
    assert not logging.getLogger("huggingface_hub").isEnabledFor(logging.INFO)
