import contextlib
import sys
from types import SimpleNamespace

import pytest

from doc_qa.providers import LocalProvider, ProviderError, get_provider

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]


def test_no_token_needed():
    provider = get_provider("local")
    assert isinstance(provider, LocalProvider)
    assert provider.model == "Qwen/Qwen2.5-1.5B-Instruct"


def test_model_from_env_and_flag(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    assert get_provider("local").model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert get_provider("local", model="my/model").model == "my/model"


def test_missing_packages_give_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ProviderError, match=r"pip install -e \"\.\[local\]\""):
        LocalProvider().complete(MESSAGES)


class _Tensor(list):
    """Just enough of a tensor for the provider: slicing, .shape and .to()."""

    @property
    def shape(self):
        return (1, len(self[0]))

    def to(self, device):
        return self


class _Tokenizer:
    pad_token_id = None
    eos_token_id = 0
    chat_template = "{{ messages }}"

    def __init__(self):
        self.seen = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.seen = messages
        return "PROMPT"

    def __call__(self, prompt, return_tensors):
        return _Inputs(input_ids=_Tensor([[1, 2, 3]]))

    def decode(self, tokens, skip_special_tokens):
        return " Three days per week [1].  " if list(tokens) == [7, 8] else "unexpected"


class _Inputs(dict):
    def to(self, device):
        return self


def _fake_torch(monkeypatch):
    # complete() only needs torch.no_grad, so the tests run without installing torch.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=contextlib.nullcontext))


def test_complete_decodes_only_new_tokens(monkeypatch):
    _fake_torch(monkeypatch)
    provider = LocalProvider()
    tokenizer = _Tokenizer()
    generate_kwargs = {}

    def generate(**kwargs):
        generate_kwargs.update(kwargs)
        return [[1, 2, 3, 7, 8]]

    monkeypatch.setattr(provider, "_load", lambda: None)
    provider._tokenizer = tokenizer
    provider._model = SimpleNamespace(generate=generate)

    assert provider.complete(MESSAGES) == "Three days per week [1]."
    assert tokenizer.seen == MESSAGES
    assert generate_kwargs["do_sample"] is False
    assert generate_kwargs["pad_token_id"] == 0


def test_generation_error_is_wrapped(monkeypatch):
    _fake_torch(monkeypatch)
    provider = LocalProvider()
    monkeypatch.setattr(provider, "_load", lambda: None)
    provider._tokenizer = _Tokenizer()
    provider._model = SimpleNamespace(generate=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("oom")))
    with pytest.raises(ProviderError, match="Local model failed to answer: oom"):
        provider.complete(MESSAGES)
