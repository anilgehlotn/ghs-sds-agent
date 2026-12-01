"""Application settings loaded from the environment / .env file.

No model name is hard-coded. A provider and a model are both read from the environment, so
switching from one vendor to another is configuration rather than a code change, and nothing
here pins a model that will be superseded.
"""

from typing import Literal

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

    LOG_LEVEL: str = "INFO"

    def api_key_for(self, provider: str) -> str | None:
        """The configured key for one provider, or None when it needs no key."""
        name = PROVIDER_KEY_NAMES.get(provider)
        return getattr(self, name) if name is not None else None
