"""Replay must not need a key, because it never calls a provider.

That is the whole point of the mode: a reviewer holding a committed cache re-derives a reported
number with no credentials. Requiring a key defeated it — found in #17, when the no-key replay
the issue asked for could not be demonstrated.

What must not change: ``live`` and ``cached`` still require the key, because both can call out,
and a miss in replay still fails with the clear error rather than silently calling anything.
"""

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from sds_agent.config import Settings
from sds_agent.llm import ReplayMiss, cache_key
from sds_agent.llm.client import LLMClient
from sds_agent.llm.providers import LLMConfigurationError, check_configuration

GEMINI = {"LLM_PROVIDER": "gemini", "LLM_MODEL": "gemini-3.5-flash-lite"}


class Answer(BaseModel):
    """The smallest schema a cached entry can hold."""

    word: str


def keyless(mode: str, **extra: str) -> Settings:
    """Settings for a hosted provider with no key anywhere, as a reviewer would have."""
    return Settings(_env_file=None, LLM_MODE=mode, **GEMINI, **extra)  # type: ignore[arg-type]


def fill_cache(directory: Path, settings: Settings, messages: list[dict[str, str]]) -> None:
    """Put one answer in the cache, as a recorded run would have left it."""
    key = cache_key(
        provider=settings.LLM_PROVIDER,
        model=settings.LLM_MODEL,
        prompt_version="v1",
        messages=messages,
        schema_name=Answer.__name__,
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{key}.json").write_text(
        json.dumps({"key": key, "metadata": {}, "response": {"word": "recorded"}}),
        encoding="utf-8",
    )


# ------------------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------------------


def test_replay_passes_the_configuration_check_with_no_key() -> None:
    """The change. Without it a reviewer gets a credentials error instead of a replay."""
    settings = keyless("replay")
    assert settings.api_key_for("gemini") is None
    check_configuration(settings)


@pytest.mark.parametrize("mode", ["live", "cached"])
def test_a_mode_that_can_call_out_still_requires_the_key(mode: str) -> None:
    """Both of these reach a provider, so a missing key is still an error at start-up."""
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY is not set"):
        check_configuration(keyless(mode))


def test_replay_still_requires_the_model() -> None:
    """The model is part of the cache key: without it every lookup is a miss.

    "Set LLM_MODEL" is a better error than "nothing cached".
    """
    with pytest.raises(LLMConfigurationError, match="LLM_MODEL is empty"):
        check_configuration(
            Settings(_env_file=None, LLM_PROVIDER="gemini", LLM_MODEL="", LLM_MODE="replay")
        )


def test_a_keyless_fallback_provider_is_also_allowed_in_replay() -> None:
    """A fallback is only ever reached by calling out, which replay does not do."""
    check_configuration(
        keyless("replay", LLM_FALLBACK_PROVIDER="groq", LLM_FALLBACK_MODEL="whatever")
    )
    with pytest.raises(LLMConfigurationError):
        check_configuration(
            keyless("cached", LLM_FALLBACK_PROVIDER="groq", LLM_FALLBACK_MODEL="whatever")
        )


# ------------------------------------------------------------------------------------------
# Serving, and missing
# ------------------------------------------------------------------------------------------


def test_replay_with_no_key_serves_a_filled_cache(tmp_path: Path) -> None:
    """End to end: no key, a recorded answer, and no provider is built or called."""
    settings = keyless("replay")
    messages = [{"role": "user", "content": "the recorded question"}]
    fill_cache(tmp_path, settings, messages)

    client = LLMClient(settings=settings, cache_dir=tmp_path)
    answer = asyncio.run(client.structured(messages, Answer, prompt_version="v1"))

    assert answer.word == "recorded"
    assert [record.cache_hit for record in client.records] == [True]
    assert client.chat_model is None, "no provider was built, so none could have been called"


def test_replay_with_no_key_and_an_empty_cache_fails_with_replay_miss(tmp_path: Path) -> None:
    """A miss must stay an error. Otherwise replay could quietly become a live run."""
    client = LLMClient(settings=keyless("replay"), cache_dir=tmp_path)

    with pytest.raises(ReplayMiss, match="no cached response"):
        asyncio.run(
            client.structured(
                [{"role": "user", "content": "never recorded"}], Answer, prompt_version="v1"
            )
        )


def test_the_replay_miss_says_how_to_record_it(tmp_path: Path) -> None:
    """The existing message, unchanged: it names the mode that would fix it."""
    client = LLMClient(settings=keyless("replay"), cache_dir=tmp_path)
    with pytest.raises(ReplayMiss) as raised:
        asyncio.run(
            client.structured([{"role": "user", "content": "x"}], Answer, prompt_version="v1")
        )
    assert "LLM_MODE=replay never calls a provider" in str(raised.value)
    assert "LLM_MODE=cached" in str(raised.value)


# ------------------------------------------------------------------------------------------
# Where the cache lives
# ------------------------------------------------------------------------------------------


def test_the_cache_directory_comes_from_the_setting(tmp_path: Path) -> None:
    """So a reviewer runs ``LLM_CACHE_DIR=eval/llm_cache`` with no copy step."""
    settings = Settings(_env_file=None, LLM_CACHE_DIR=str(tmp_path / "elsewhere"))
    client = LLMClient(settings=settings)
    assert client.cache.directory == tmp_path / "elsewhere"


def test_an_explicit_cache_directory_still_wins(tmp_path: Path) -> None:
    """Which is what lets a test, or anything needing its own cache, keep one."""
    settings = Settings(_env_file=None, LLM_CACHE_DIR=str(tmp_path / "setting"))
    client = LLMClient(settings=settings, cache_dir=tmp_path / "explicit")
    assert client.cache.directory == tmp_path / "explicit"


def test_the_default_setting_matches_the_modules_own_default() -> None:
    """The literal is written twice — in ``config`` and in ``llm.cache`` — so it is held equal.

    ``config`` cannot import it from the LLM layer, which imports ``config``.
    """
    from sds_agent.llm.cache import CACHE_DIR

    assert Settings(_env_file=None).LLM_CACHE_DIR == str(CACHE_DIR)


def test_the_committed_cache_directory_is_a_real_replay_source() -> None:
    """``eval/llm_cache`` is what the documented no-key command points at."""
    directory = Path("eval/llm_cache")
    if not directory.is_dir():  # pragma: no cover - only before #17 prepared it
        pytest.skip("eval/llm_cache has not been prepared yet")
    entries = sorted(directory.glob("*.json"))
    assert entries, "the committed cache should hold the entries a replay needs"
    first = json.loads(entries[0].read_text(encoding="utf-8"))
    assert set(first) == {"key", "metadata", "response"}
    assert first["metadata"].get("model"), "each entry records the model it came from"
