from types import SimpleNamespace
from unittest.mock import patch

import pytest

from doc_qa.providers import (
    DEFAULT_PROVIDER,
    HuggingFaceProvider,
    OpenAIProvider,
    ProviderError,
    get_provider,
)

MESSAGES = [{"role": "user", "content": "hi"}]


def _chat_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_default_provider_is_huggingface():
    assert DEFAULT_PROVIDER == "huggingface"


def test_unknown_provider():
    with pytest.raises(ProviderError, match="Unknown provider"):
        get_provider("nope")


@pytest.mark.parametrize("name, env", [("huggingface", "HF_TOKEN"), ("openai", "OPENAI_API_KEY")])
def test_missing_api_key(name, env):
    with pytest.raises(ProviderError, match=env):
        get_provider(name)


@patch("openai.OpenAI")
def test_openai_complete(mock_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = mock_openai.return_value
    client.chat.completions.create.return_value = _chat_response("reply")

    provider = get_provider("openai")
    assert isinstance(provider, OpenAIProvider)
    assert provider.model == "gpt-4o-mini"
    assert provider.complete(MESSAGES) == "reply"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-4o-mini"
    assert kwargs["messages"] == MESSAGES


@patch("openai.OpenAI")
def test_openai_model_from_env_and_flag(mock_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    assert get_provider("openai").model == "env-model"
    assert get_provider("openai", model="flag-model").model == "flag-model"


@patch("openai.OpenAI")
def test_openai_error_is_wrapped(mock_openai):
    from openai import OpenAIError

    mock_openai.return_value.chat.completions.create.side_effect = OpenAIError("boom")
    provider = OpenAIProvider(api_key="sk-test")
    with pytest.raises(ProviderError, match="OpenAI request failed"):
        provider.complete(MESSAGES)


@patch("openai.OpenAI")
def test_openai_empty_reply(mock_openai):
    mock_openai.return_value.chat.completions.create.return_value = _chat_response("")
    with pytest.raises(ProviderError, match="empty"):
        OpenAIProvider(api_key="sk-test").complete(MESSAGES)


@patch("huggingface_hub.InferenceClient")
def test_huggingface_complete(mock_client_cls, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    client = mock_client_cls.return_value
    client.chat_completion.return_value = _chat_response("reply")

    provider = get_provider("huggingface")
    assert isinstance(provider, HuggingFaceProvider)
    assert provider.complete(MESSAGES) == "reply"
    assert mock_client_cls.call_args.kwargs["model"] == HuggingFaceProvider.default_model
    assert mock_client_cls.call_args.kwargs["token"] == "hf_test"
    assert client.chat_completion.call_args.kwargs["messages"] == MESSAGES


@patch("huggingface_hub.InferenceClient")
def test_huggingface_error_is_wrapped(mock_client_cls):
    mock_client_cls.return_value.chat_completion.side_effect = RuntimeError("503")
    with pytest.raises(ProviderError, match="Hugging Face request failed"):
        HuggingFaceProvider(api_key="hf_test").complete(MESSAGES)


@patch("huggingface_hub.InferenceClient")
def test_huggingface_empty_reply(mock_client_cls):
    mock_client_cls.return_value.chat_completion.return_value = _chat_response(None)
    with pytest.raises(ProviderError, match="empty"):
        HuggingFaceProvider(api_key="hf_test").complete(MESSAGES)


class _HTTPError(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status)


@pytest.mark.parametrize(
    "error, expected",
    [
        (
            _HTTPError(
                "Bad request: {'message': \"The requested model 'x' is not supported by any provider "
                "you have enabled.\", 'code': 'model_not_supported'}",
                400,
            ),
            "settings/inference-providers",
        ),
        (
            _HTTPError("403 Forbidden: This authentication method does not have sufficient permissions", 403),
            "Make calls to Inference Providers",
        ),
        (_HTTPError("401 Unauthorized", 401), "invalid or expired"),
        (_HTTPError("402 Payment Required", 402), "credit"),
    ],
)
@patch("huggingface_hub.InferenceClient")
def test_huggingface_errors_include_hint(mock_client_cls, error, expected):
    mock_client_cls.return_value.chat_completion.side_effect = error
    with pytest.raises(ProviderError) as info:
        HuggingFaceProvider(api_key="hf_test").complete(MESSAGES)
    assert expected in str(info.value)
    assert "Hint:" in str(info.value)


@patch("huggingface_hub.InferenceClient")
def test_huggingface_unknown_error_has_no_hint(mock_client_cls):
    mock_client_cls.return_value.chat_completion.side_effect = RuntimeError("connection reset")
    with pytest.raises(ProviderError) as info:
        HuggingFaceProvider(api_key="hf_test").complete(MESSAGES)
    assert "Hint:" not in str(info.value)


@patch("huggingface_hub.InferenceClient")
def test_huggingface_model_override_with_routing_suffix(mock_client_cls, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct:fastest")
    provider = get_provider("huggingface")
    assert provider.model == "meta-llama/Llama-3.1-8B-Instruct:fastest"
    assert mock_client_cls.call_args.kwargs["model"] == "meta-llama/Llama-3.1-8B-Instruct:fastest"
    assert get_provider("huggingface", model="Qwen/Qwen3-8B").model == "Qwen/Qwen3-8B"
