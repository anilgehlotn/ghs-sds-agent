"""The LLM layer: structured output, schema repair, backoff, fallback, cache and keys.

No test here reaches a network or needs a key. The chat model is always a fake, and the one
test that checks a real provider would be built asserts on the error raised when its key is
missing.
"""

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from sds_agent.config import Settings
from sds_agent.llm.cache import ReplayMiss, ResponseCache, cache_key
from sds_agent.llm.client import MAX_ATTEMPTS, LLMClient, LLMError, is_retryable
from sds_agent.llm.fake import FakeChatModel, FakeRateLimit, FakeServerError
from sds_agent.llm.providers import (
    HOSTED_PROVIDERS,
    LLMConfigurationError,
    build_chat_model,
    check_configuration,
)


class Answer(BaseModel):
    """A tiny structured output."""

    model_config = ConfigDict(extra="forbid")

    text: str


def settings(**overrides: object) -> Settings:
    """Settings with no .env interference."""
    base: dict[str, object] = {
        "LLM_PROVIDER": "fake",
        "LLM_MODEL": "fake-model-1",
        "LLM_MODE": "live",
        "GEMINI_API_KEY": None,
        "GROQ_API_KEY": None,
        "ANTHROPIC_API_KEY": None,
        "OPENAI_API_KEY": None,
        "LLM_FALLBACK_PROVIDER": None,
        "LLM_FALLBACK_MODEL": "",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def client(tmp_path, chat_model, **overrides: object) -> LLMClient:
    """A client wired to a fake chat model and a temporary cache."""
    return LLMClient(
        settings=settings(**overrides), cache_dir=tmp_path / "cache", chat_model=chat_model
    )


def ask(llm: LLMClient, prompt: str = "write something") -> Answer:
    """One structured call."""
    return asyncio.run(
        llm.structured([{"role": "user", "content": prompt}], Answer, prompt_version="v1")
    )


# ------------------------------------------------------------------------------------------
# Structured output
# ------------------------------------------------------------------------------------------


def test_a_structured_call_returns_the_model(tmp_path) -> None:
    """The happy path: a validated model, and a record of the call."""
    fake = FakeChatModel(answers=[Answer(text="done")])
    llm = client(tmp_path, fake)
    assert ask(llm).text == "done"
    assert fake.call_count == 1
    assert llm.records[0].provider == "fake"
    assert llm.records[0].cache_hit is False


def test_a_dict_answer_is_validated_into_the_model(tmp_path) -> None:
    """Some integrations hand back a dict rather than the model."""
    llm = client(tmp_path, FakeChatModel(answers=[{"text": "from a dict"}]))
    assert ask(llm).text == "from a dict"


def test_an_invalid_answer_is_retried_once_with_the_error(tmp_path) -> None:
    """A schema failure is repaired by quoting the validation error back."""
    fake = FakeChatModel(answers=[{"wrong_field": "nope"}, Answer(text="corrected")])
    llm = client(tmp_path, fake)

    assert ask(llm).text == "corrected"
    assert fake.call_count == 2
    assert "did not match the required schema" in fake.last_prompt
    assert llm.records[0].repaired is True


def test_a_second_invalid_answer_ends_this_providers_turn(tmp_path) -> None:
    """Two failures is the model saying it cannot produce the shape.

    It is asked twice — once, and once more with the validation error quoted back — and no
    more: backing off will not teach it a schema. With no other link configured the call
    then ends, as :class:`UnusableOutput` inside the exhausted-chain signal. That the next
    link *is* tried when there is one is
    ``test_provider_chain.py``'s business.
    """
    fake = FakeChatModel(answers=[{"wrong": 1}, {"still_wrong": 2}])
    llm = client(tmp_path, fake)

    with pytest.raises(LLMError, match="returned unusable output"):
        ask(llm)

    assert fake.call_count == 2, "the answer and one repair, never a third"


# ------------------------------------------------------------------------------------------
# Rate limits and failures
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [FakeRateLimit(), FakeServerError(), RuntimeError("503 overloaded")],
)
def test_transient_errors_are_recognised(error: BaseException) -> None:
    """A 429 or a 5xx is worth retrying; a bad request is not."""
    assert is_retryable(error) is True
    assert is_retryable(ValueError("invalid argument: temperature must be >= 0")) is False


def test_two_rate_limits_then_success(tmp_path, monkeypatch) -> None:
    """The call succeeds on the third attempt, and the record says so."""
    monkeypatch.setattr(
        "sds_agent.llm.client.LLMClient._sleep_before_retry", _no_sleep, raising=True
    )
    fake = FakeChatModel(answers=[FakeRateLimit(), FakeRateLimit(), Answer(text="third time")])
    llm = client(tmp_path, fake)

    assert ask(llm).text == "third time"
    assert fake.call_count == 3
    assert llm.records[0].attempts == 3
    assert llm.records[0].fell_back is False


def test_persistent_failure_switches_to_the_fallback(tmp_path, monkeypatch) -> None:
    """When one provider keeps failing, the configured fallback answers instead."""
    monkeypatch.setattr(
        "sds_agent.llm.client.LLMClient._sleep_before_retry", _no_sleep, raising=True
    )
    primary = FakeChatModel(answers=[FakeServerError()])
    fallback = FakeChatModel(answers=[Answer(text="from the fallback")])
    llm = LLMClient(
        settings=settings(LLM_FALLBACK_PROVIDER="fake", LLM_FALLBACK_MODEL="fake-model-2"),
        cache_dir=tmp_path / "cache",
        chat_model=primary,
        fallback_chat_model=fallback,
    )

    assert ask(llm).text == "from the fallback"
    assert primary.call_count == MAX_ATTEMPTS
    assert fallback.call_count == 1
    record = llm.records[0]
    assert record.fell_back is True
    assert record.model == "fake-model-2"


def test_everything_failing_raises(tmp_path, monkeypatch) -> None:
    """With no fallback and nothing working, the client raises rather than inventing."""
    monkeypatch.setattr(
        "sds_agent.llm.client.LLMClient._sleep_before_retry", _no_sleep, raising=True
    )
    fake = FakeChatModel(answers=[FakeRateLimit()])
    llm = client(tmp_path, fake)
    with pytest.raises(LLMError, match="failed after"):
        ask(llm)
    assert fake.call_count == MAX_ATTEMPTS


async def _no_sleep(self, attempt: int) -> None:
    """Replace the backoff so the retry tests do not actually wait."""
    return None


def test_concurrency_is_bounded(tmp_path) -> None:
    """The gate is sized from the setting, so a provider is not flooded.

    That the limit also holds across threads and event loops is what
    ``tests/unit/llm/test_concurrency.py`` measures, through the real graph; here it is only
    the sizing.
    """
    llm = client(tmp_path, FakeChatModel(answers=[Answer(text="x")]), LLM_MAX_CONCURRENCY=3)
    assert llm._gate.limit == 3
    floor = client(tmp_path, FakeChatModel(answers=[Answer(text="x")]), LLM_MAX_CONCURRENCY=0)
    assert floor._gate.limit == 1, "a zero limit would deadlock"


# ------------------------------------------------------------------------------------------
# The cache
# ------------------------------------------------------------------------------------------


def test_live_mode_calls_and_writes(tmp_path) -> None:
    """A live call always happens, and its answer is recorded for later."""
    fake = FakeChatModel(answers=[Answer(text="written")])
    llm = client(tmp_path, fake, LLM_MODE="live")
    ask(llm)
    assert fake.call_count == 1
    assert list((tmp_path / "cache").glob("*.json"))


def test_cached_mode_serves_a_hit_without_calling(tmp_path) -> None:
    """The second identical question costs nothing."""
    fake = FakeChatModel(answers=[Answer(text="once")])
    first = client(tmp_path, fake, LLM_MODE="live")
    ask(first)

    second = client(tmp_path, fake, LLM_MODE="cached")
    assert ask(second).text == "once"
    assert fake.call_count == 1, "the cache should have answered"
    assert second.records[0].cache_hit is True


def test_cached_mode_calls_on_a_miss(tmp_path) -> None:
    """A different prompt is a different question."""
    fake = FakeChatModel(answers=[Answer(text="a"), Answer(text="b")])
    llm = client(tmp_path, fake, LLM_MODE="cached")
    assert ask(llm, "first").text == "a"
    assert ask(llm, "second").text == "b"
    assert fake.call_count == 2


def test_replay_mode_raises_on_a_miss(tmp_path) -> None:
    """An evaluation must not quietly reach a provider."""
    fake = FakeChatModel(answers=[Answer(text="never reached")])
    llm = client(tmp_path, fake, LLM_MODE="replay")
    with pytest.raises(ReplayMiss, match="no cached response"):
        ask(llm)
    assert fake.call_count == 0


def test_replay_mode_serves_a_hit(tmp_path) -> None:
    """What was recorded can be replayed exactly."""
    fake = FakeChatModel(answers=[Answer(text="recorded")])
    ask(client(tmp_path, fake, LLM_MODE="live"))
    replay = client(tmp_path, fake, LLM_MODE="replay")
    assert ask(replay).text == "recorded"
    assert fake.call_count == 1


@pytest.mark.parametrize(
    "changed",
    [
        {"provider": "other"},
        {"model": "other-model"},
        {"prompt_version": "v2"},
        {"messages": [{"role": "user", "content": "different"}]},
        {"schema_name": "OtherSchema"},
    ],
)
def test_every_part_of_the_key_changes_it(changed: dict) -> None:
    """Change anything that could change the answer and it is a different entry."""
    base = {
        "provider": "fake",
        "model": "m",
        "prompt_version": "v1",
        "messages": [{"role": "user", "content": "hello"}],
        "schema_name": "Answer",
    }
    assert cache_key(**base) != cache_key(**{**base, **changed})  # type: ignore[arg-type]


def test_the_key_ignores_dictionary_ordering() -> None:
    """The same request hashes the same way however the dicts were built."""
    first = cache_key(
        provider="fake",
        model="m",
        prompt_version="v1",
        messages=[{"role": "user", "content": "hi"}],
        schema_name="Answer",
    )
    second = cache_key(
        schema_name="Answer",
        messages=[{"content": "hi", "role": "user"}],
        prompt_version="v1",
        model="m",
        provider="fake",
    )
    assert first == second


def test_an_unreadable_entry_counts_as_a_miss(tmp_path) -> None:
    """A truncated file from an interrupted write must not stop a run."""
    cache = ResponseCache(tmp_path)
    cache.directory.mkdir(parents=True, exist_ok=True)
    cache.path_for("broken").write_text("{not json", encoding="utf-8")
    assert cache.get("broken") is None


# ------------------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "key_name"),
    [
        ("gemini", "GEMINI_API_KEY"),
        ("groq", "GROQ_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
    ],
)
def test_a_missing_key_is_a_clear_error(provider: str, key_name: str) -> None:
    """Named setting, and the way out, both in the message. No silent fallback."""
    active = settings(LLM_PROVIDER=provider, LLM_MODEL="some-model")
    with pytest.raises(LLMConfigurationError) as caught:
        check_configuration(active)
    message = str(caught.value)
    assert key_name in message
    assert "LLM_PROVIDER=template" in message


def test_a_missing_model_is_a_clear_error() -> None:
    """No model name is defaulted, so an empty one must be reported."""
    active = settings(LLM_PROVIDER="openai", OPENAI_API_KEY="sk-test", LLM_MODEL="")
    with pytest.raises(LLMConfigurationError, match="LLM_MODEL is empty"):
        check_configuration(active)


def test_a_missing_fallback_key_is_also_an_error() -> None:
    """A fallback that cannot work is not a fallback."""
    active = settings(
        LLM_PROVIDER="template",
        LLM_FALLBACK_PROVIDER="groq",
        LLM_FALLBACK_MODEL="some-model",
    )
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        check_configuration(active)


def test_template_and_fake_need_no_key() -> None:
    """The default configuration works on a machine with no credentials at all."""
    check_configuration(settings(LLM_PROVIDER="template", LLM_MODEL=""))
    check_configuration(settings(LLM_PROVIDER="fake", LLM_MODEL=""))


def test_template_has_no_chat_model() -> None:
    """Asking for a chat model for a no-LLM provider is a programming error."""
    with pytest.raises(LLMConfigurationError, match="makes no API call"):
        build_chat_model("template", "", settings())


def test_an_unknown_provider_is_rejected() -> None:
    """A typo is reported as a typo, not as a missing key for a provider that cannot exist."""
    active = settings(LLM_PROVIDER="template")
    with pytest.raises(LLMConfigurationError) as caught:
        build_chat_model("gemeni", "m", active)
    message = str(caught.value)
    assert "unknown LLM provider 'gemeni'" in message
    for name in HOSTED_PROVIDERS:
        assert name in message, "the error should list what is valid"


def test_the_provider_literal_rejects_a_typo_from_the_environment() -> None:
    """The setting itself is typed, so a bad LLM_PROVIDER fails before any run starts."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        settings(LLM_PROVIDER="gemeni")


def test_the_manifest_reports_what_answered(tmp_path) -> None:
    """Provider, model and prompt version per schema, for the run manifest."""
    llm = client(tmp_path, FakeChatModel(answers=[Answer(text="x")]))
    ask(llm)
    assert llm.manifest_models() == {"Answer": "fake/fake-model-1"}
    assert llm.manifest_prompt_versions() == {"Answer": "v1"}
