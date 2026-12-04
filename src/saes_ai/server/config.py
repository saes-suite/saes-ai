"""Environment-driven chatbot capability and policy configuration for SAES-AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

ChatbotMode = Literal["local", "managed", "disabled"]


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return None


def _is_multiuser_mode() -> bool:
    raw = _parse_optional_bool(os.getenv("SAES_MULTIUSER_MODE"))
    return bool(raw)


def _normalize_provider(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    val = raw.strip().lower()
    if val == "google":
        return "gemini"
    if val == "ollama":
        return "local"
    if val in {"openai", "anthropic", "gemini", "local"}:
        return val
    return None


def _provider_has_credentials(provider: str, base_url: str | None) -> bool:
    if provider == "openai":
        return bool((os.getenv("OPENAI_API_KEY") or "").strip())
    if provider == "anthropic":
        return bool((os.getenv("ANTHROPIC_API_KEY") or "").strip())
    if provider == "gemini":
        return bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip())
    if provider == "local":
        return bool(
            (base_url or "").strip()
            or (os.getenv("SAES_OLLAMA_BASE_URL") or "").strip()
            or (os.getenv("OLLAMA_HOST") or "").strip()
        )
    return False


def _detect_configured_provider(base_url: str | None) -> str | None:
    explicit = _normalize_provider(os.getenv("SAES_AI_PROVIDER"))
    if explicit is not None:
        return explicit if _provider_has_credentials(explicit, base_url) else None

    for candidate in ("openai", "anthropic", "gemini"):
        if _provider_has_credentials(candidate, base_url):
            return candidate
    if base_url and base_url.strip():
        return "local"
    return None


@dataclass(frozen=True)
class ChatbotConfig:
    """Resolved runtime capability policy for the SAES-AI server."""

    enabled: bool
    mode: ChatbotMode
    allow_provider_config: bool
    multiuser_mode: bool = False
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    reason: str | None = None


def get_chatbot_config() -> ChatbotConfig:
    """Resolve whether the chatbot is ``local``, ``managed``, or ``disabled``.

    - In default single-user mode (``SAES_MULTIUSER_MODE=false``), the chatbot
      runs in ``local`` mode with full client-side provider/key configuration
      unless explicitly disabled via ``SAES_AI_ENABLED=false``.
    - In web multi-user mode (``SAES_MULTIUSER_MODE=true``), the chatbot runs
      in ``managed`` mode when a server-side provider, credentials/host, and
      ``SAES_AI_MODEL`` are configured; otherwise it enters ``disabled`` mode
      cleanly without requiring secrets at startup.
    """
    multiuser = _is_multiuser_mode()
    explicit_enabled = _parse_optional_bool(os.getenv("SAES_AI_ENABLED"))
    explicit_mode = (os.getenv("SAES_AI_MODE") or "").strip().lower()

    if explicit_enabled is False or explicit_mode == "disabled":
        return ChatbotConfig(
            enabled=False,
            mode="disabled",
            allow_provider_config=False,
            multiuser_mode=multiuser,
            reason="AI assistant is disabled by server configuration.",
        )

    if not multiuser and explicit_mode != "managed":
        return ChatbotConfig(
            enabled=True,
            mode="local",
            allow_provider_config=True,
            multiuser_mode=False,
        )

    # Managed web mode: requires both a valid configured provider+credentials and a model
    raw_base_url = (os.getenv("SAES_AI_BASE_URL") or "").strip() or None
    model = (os.getenv("SAES_AI_MODEL") or "").strip() or None
    provider = _detect_configured_provider(raw_base_url)

    if provider and model:
        effective_base_url = raw_base_url
        if provider == "local" and not effective_base_url:
            effective_base_url = (
                (os.getenv("SAES_OLLAMA_BASE_URL") or "").strip()
                or (os.getenv("OLLAMA_HOST") or "").strip()
                or None
            )
        return ChatbotConfig(
            enabled=True,
            mode="managed",
            allow_provider_config=False,
            multiuser_mode=multiuser,
            provider=provider,
            model=model,
            base_url=effective_base_url,
        )

    return ChatbotConfig(
        enabled=False,
        mode="disabled",
        allow_provider_config=False,
        multiuser_mode=multiuser,
        reason="No LLM provider and model configured for this deployment.",
    )
