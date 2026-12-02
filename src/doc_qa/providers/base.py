from __future__ import annotations

import os
from abc import ABC, abstractmethod


class ProviderError(RuntimeError):
    """Raised for missing keys, network failures, or bad API responses."""


class Provider(ABC):
    """Common interface for the AI backends."""

    name: str = ""
    api_key_env: str = ""
    model_env: str = ""
    default_model: str = ""
    requires_api_key: bool = True

    def __init__(self, api_key: str = "", model: str | None = None, timeout: float = 60.0) -> None:
        if self.requires_api_key and not api_key:
            raise ProviderError(
                f"No API key for {self.name}. Set {self.api_key_env} in your environment or .env file."
            )
        self.api_key = api_key
        self.model = model or self.default_model
        self.timeout = timeout

    @classmethod
    def from_env(cls, model: str | None = None) -> Provider:
        api_key = os.getenv(cls.api_key_env, "").strip() if cls.api_key_env else ""
        model = model or os.getenv(cls.model_env, "").strip() or None
        return cls(api_key=api_key, model=model)

    @abstractmethod
    def complete(
        self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 400
    ) -> str:
        """Send chat messages and return the reply text."""
