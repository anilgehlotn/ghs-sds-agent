"""Application settings loaded from the environment / .env file.

No model name is hard-coded. A provider and a model are both read from the environment, so
switching from one vendor to another is configuration rather than a code change, and nothing
here pins a model that will be superseded.
"""

from typing import Any, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["template", "fake", "gemini", "groq", "anthropic", "openai"]
"""Where prose comes from. ``template`` uses no LLM; ``fake`` exists for tests."""

LLMMode = Literal["live", "cached", "replay"]
"""How the LLM cache is used. See ``sds_agent.llm.cache``."""

PROVIDER_KEY_NAMES: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}
"""The setting each hosted provider needs. ``template`` and ``fake`` need none."""


class Settings(BaseSettings):
    """Runtime configuration for the SDS agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GEMINI_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None

    LLM_PROVIDER: LLMProvider = "template"
    LLM_MODEL: str = ""
    LLM_FALLBACK_PROVIDER: LLMProvider | None = None
    LLM_FALLBACK_MODEL: str = ""
    LLM_MODE: LLMMode = "cached"
    LLM_MAX_CONCURRENCY: int = 2
    LLM_TEMPERATURE: float = 0.0

    LLM_CACHE_DIR: str = "data/llm_cache"
    """Where cached provider responses are read from and written to.

    Pointing it at a committed directory is how a reviewer reproduces a reported run without a
    key: ``LLM_MODE=replay LLM_CACHE_DIR=eval/llm_cache`` reads the answers a reported number
    came from and never reaches a provider. The default is the local, git-ignored cache, so
    nothing changes for an ordinary run.

    The literal is repeated in ``llm.cache.CACHE_DIR``, which is the default for a
    ``ResponseCache`` built directly; a test holds the two equal, because importing one from
    the other would make ``config`` depend on the LLM layer that depends on it.
    """

    LOG_LEVEL: str = "INFO"

    @field_validator(
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "LLM_FALLBACK_PROVIDER",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        """Treat an empty value in the environment as "not set".

        ``.env.example`` lists every optional variable with an empty value, because a reader
        has to be able to see what can be configured. A dotenv file has no way to say "absent"
        other than by leaving the value blank, so ``cp .env.example .env`` hands these fields
        the empty string. For ``LLM_FALLBACK_PROVIDER`` that was a startup crash — ``""`` is
        not one of the allowed providers — and for an API key it was worse than a crash: the
        key read as present and empty, which is a credential this process does not have.

        Whitespace is stripped first, so a line left as ``GEMINI_API_KEY= `` is also unset
        rather than a key made of one space.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    def api_key_for(self, provider: str) -> str | None:
        """The configured key for one provider, or None when it needs no key.

        None means both "this provider needs no key" and "no key is configured"; the caller
        that cares about the difference knows which provider it asked about.
        """
        name = PROVIDER_KEY_NAMES.get(provider)
        return getattr(self, name) if name is not None else None
