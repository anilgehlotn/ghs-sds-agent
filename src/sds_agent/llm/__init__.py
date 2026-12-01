"""The provider-agnostic LLM layer: structured output, caching, backoff and fallback."""

from sds_agent.llm.cache import CACHE_DIR, ReplayMiss, ResponseCache, cache_key
from sds_agent.llm.client import LLMCallRecord, LLMClient, LLMError, is_retryable
from sds_agent.llm.providers import (
    NO_KEY_PROVIDERS,
    LLMConfigurationError,
    build_chat_model,
    check_configuration,
    require_api_key,
    require_model,
)

__all__ = [
    "CACHE_DIR",
    "NO_KEY_PROVIDERS",
    "LLMCallRecord",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "ReplayMiss",
    "ResponseCache",
    "build_chat_model",
    "cache_key",
    "check_configuration",
    "is_retryable",
    "require_api_key",
    "require_model",
]
