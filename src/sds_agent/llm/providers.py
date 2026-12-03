"""Building a chat model for a configured provider.

Each hosted provider is reached through its LangChain integration, so the client code below
talks to one interface whichever vendor is configured. The integrations are imported lazily:
installing five SDKs should not mean importing five SDKs on every run.

A missing key is an error at startup, never a silent downgrade. Falling back to the template
provider because a key was absent would hand back a document that looks the same as one an
LLM wrote, and nothing in the output would say which it was.
"""

import logging
from typing import Any

from sds_agent.config import PROVIDER_KEY_NAMES, Settings

LOGGER = logging.getLogger(__name__)

NO_KEY_PROVIDERS = frozenset({"template", "fake"})
"""Providers that make no network call and so need no credentials."""

HOSTED_PROVIDERS = ("gemini", "groq", "anthropic", "openai")
"""The providers that can be built. Checked before anything else, so a typo in the name is
reported as a typo rather than as a missing key for a provider that does not exist."""


class LLMConfigurationError(RuntimeError):
    """The provider cannot be built from the current settings."""


def require_api_key(provider: str, settings: Settings) -> str:
    """The provider's key, or a clear error naming what to set."""
    key = settings.api_key_for(provider)
    if key:
        return key
    name = PROVIDER_KEY_NAMES.get(provider, "the provider's API key")
    raise LLMConfigurationError(
        f"LLM_PROVIDER is {provider!r} but {name} is not set. "
        f"Set {name} in your .env, or set LLM_PROVIDER=template to run without an LLM."
    )


def require_model(provider: str, model: str) -> str:
    """The model id, or a clear error. No model name is defaulted on purpose."""
    if model:
        return model
    raise LLMConfigurationError(
        f"LLM_PROVIDER is {provider!r} but LLM_MODEL is empty. Set LLM_MODEL to the model "
        "you want to call; this project does not pin a default model name."
    )


def build_chat_model(
    provider: str,
    model: str,
    settings: Settings,
    *,
    temperature: float | None = None,
    api_key: str | None = None,
) -> Any:
    """A LangChain chat model for one provider, validated against the settings.

    ``api_key`` overrides the one the settings hold, which is how a chain reaches a
    provider's second key slot without a second ``Settings`` object. Left unset, the
    provider's own variable answers exactly as before.
    """
    if provider in NO_KEY_PROVIDERS:
        raise LLMConfigurationError(
            f"provider {provider!r} makes no API call and has no chat model"
        )
    if provider not in HOSTED_PROVIDERS:
        raise LLMConfigurationError(
            f"unknown LLM provider {provider!r}; expected one of "
            f"{', '.join((*HOSTED_PROVIDERS, *sorted(NO_KEY_PROVIDERS)))}"
        )

    api_key = api_key or require_api_key(provider, settings)
    model_name = require_model(provider, model)
    kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
    }

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(google_api_key=api_key, **kwargs)
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(api_key=api_key, **kwargs)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(api_key=api_key, **kwargs)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(api_key=api_key, **kwargs)

    raise LLMConfigurationError(  # pragma: no cover - HOSTED_PROVIDERS is checked above
        f"provider {provider!r} is listed as hosted but has no integration wired up"
    )


def check_configuration(settings: Settings) -> None:
    """Fail now if the configured providers cannot work, rather than mid-run.

    Called when the graph is built, so a missing key is reported before any work is done.

    **``replay`` needs no key**, and requiring one defeated the mode's whole purpose: replay
    serves answers from the cache and raises :class:`~sds_agent.llm.cache.ReplayMiss` rather
    than call anything, so a reviewer holding a committed cache can re-derive a reported number
    with no credentials at all. The model is still required in every mode, because it is part
    of the cache key: a missing or different model id turns every lookup into a miss, and
    "wrong model" is a better error than "nothing cached".

    **A chain is checked differently from a single provider.** With ``LLM_PROVIDER_CHAIN``
    set, a missing key is not an error — it is the ordinary case the chain exists for, and
    the link is skipped with a line naming the variable. What is still an error is a chain
    with nothing in it but the template, when the settings asked for a model: that is a
    deployment that will silently produce templated prose, and silence is the thing this
    project refuses.
    """
    replaying = settings.LLM_MODE == "replay"
    if settings.LLM_PROVIDER_CHAIN.strip():
        check_chain(settings)
        return
    if settings.LLM_PROVIDER not in NO_KEY_PROVIDERS:
        if not replaying:
            require_api_key(settings.LLM_PROVIDER, settings)
        require_model(settings.LLM_PROVIDER, settings.LLM_MODEL)
    fallback = settings.LLM_FALLBACK_PROVIDER
    if fallback is not None and fallback not in NO_KEY_PROVIDERS:
        if not replaying:
            require_api_key(fallback, settings)
        require_model(fallback, settings.LLM_FALLBACK_MODEL)


def check_chain(settings: Settings) -> list[str]:
    """Resolve ``LLM_PROVIDER_CHAIN`` and report, by name, every slot that was skipped.

    Returns the skip lines so a caller can log or show them. Each names the environment
    variable that was empty — ``gemini key 2: not configured`` — and never its value, which
    is the whole discipline of this feature: a credential may decide what happens, and must
    never appear in anything that is written down.

    A model is still required for every provider named in the chain, for the same reason as
    above: the model id is part of the cache key.
    """
    from sds_agent.llm.chain import configured_chain, model_for

    links, skipped = configured_chain(settings)
    for link in links:
        if link.provider not in NO_KEY_PROVIDERS:
            require_model(link.provider, model_for(link.provider, settings))
    for line in skipped:
        LOGGER.info("provider chain: %s", line)
    if all(link.provider in NO_KEY_PROVIDERS for link in links):
        LOGGER.warning(
            "provider chain: no key is configured for any provider in %r; every section "
            "will be templated. Set a key, or set LLM_PROVIDER=template to say so plainly.",
            settings.LLM_PROVIDER_CHAIN,
        )
    return skipped
