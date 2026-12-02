from __future__ import annotations

from doc_qa.providers.base import Provider, ProviderError

TOKENS_URL = "https://huggingface.co/settings/tokens"
PROVIDER_SETTINGS_URL = "https://huggingface.co/settings/inference-providers"


class HuggingFaceProvider(Provider):
    """Uses the Hugging Face Inference Providers API, which has a free monthly credit.

    The model name may carry a routing suffix understood by the Hugging Face router,
    for example ``openai/gpt-oss-20b:fastest``, ``:cheapest`` or a provider name such
    as ``:groq``.
    """

    name = "huggingface"
    api_key_env = "HF_TOKEN"
    model_env = "HF_MODEL"
    # Open-weight model served by many inference providers, so it works with the
    # providers most accounts have enabled by default.
    default_model = "openai/gpt-oss-20b"

    def __init__(self, api_key: str, model: str | None = None, timeout: float = 60.0) -> None:
        super().__init__(api_key, model, timeout)
        from huggingface_hub import InferenceClient

        self._client = InferenceClient(model=self.model, token=self.api_key, timeout=self.timeout)

    def complete(
        self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 1024
    ) -> str:
        # max_tokens is higher than for OpenAI because reasoning models spend part of
        # the budget on reasoning before writing the answer.
        try:
            response = self._client.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # huggingface_hub raises several unrelated error types
            raise ProviderError(f"Hugging Face request failed: {exc}{_hint_for(exc, self.model)}") from exc

        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise ProviderError(
                "Hugging Face returned an empty response. "
                f"Try another model with -m or HF_MODEL (current: {self.model})."
            )
        return content


def _hint_for(exc: Exception, model: str) -> str:
    """Return a short, actionable hint for the most common Hugging Face errors."""
    message = str(exc).lower()
    status = getattr(getattr(exc, "response", None), "status_code", None)

    if "model_not_supported" in message or "not supported by any provider" in message:
        return (
            f"\n\nHint: no inference provider you have enabled serves '{model}'.\n"
            "  - Use another model: set HF_MODEL in .env or pass -m, "
            "e.g. -m openai/gpt-oss-120b\n"
            f"  - Or enable more providers at {PROVIDER_SETTINGS_URL}"
        )
    if status == 403 or "sufficient permissions" in message or "403" in message:
        return (
            "\n\nHint: your token cannot call Inference Providers. A 'Read' token is not enough.\n"
            f"  Create a fine-grained token at {TOKENS_URL} with "
            "'Make calls to Inference Providers' ticked, and put it in HF_TOKEN."
        )
    if status == 401 or "401" in message or "invalid username or password" in message:
        return f"\n\nHint: HF_TOKEN is invalid or expired. Create a new one at {TOKENS_URL}."
    if status == 402 or "402" in message or "exceeded your monthly included credits" in message:
        return (
            "\n\nHint: your free Inference Providers credit for this month is used up. "
            "Wait for it to reset, or use --provider local (no token) or --provider openai."
        )
    return ""
