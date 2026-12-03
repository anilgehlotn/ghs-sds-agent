"""The provider chain, driven entirely by the fake provider: no key, no network, no cost.

Every scenario the chain exists for is here — a spent key handing over to the next slot, a
spent provider handing over to the next vendor, everything spent handing over to the template
that cannot fail, a slot skipped because it was never configured, and a cooldown that stops a
refused key being asked again on the next section.

The one that matters most is the negative test: a schema error is never swallowed.
A fallback chain is a machine for turning failures into silence, and the single thing it must
never absorb is a failure of ours. A ``ValidationError`` means our schema and the model
disagree; the next provider would be asked the same malformed question, and whatever came
back would bury the bug under somebody else's prose.
"""

import asyncio
import time
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from sds_agent.config import Settings
from sds_agent.llm.chain import (
    COOLDOWN_SECONDS,
    Cooldowns,
    Link,
    configured_chain,
    is_switchable,
)
from sds_agent.llm.client import (
    MAX_ATTEMPTS,
    AllProvidersExhausted,
    LLMClient,
    LLMError,
)
from sds_agent.llm.fake import FakeChatModel


class Answer(BaseModel):
    """The smallest schema a call can be asked for."""

    text: str


class RateLimit(RuntimeError):
    """What a provider raises when the free tier is spent for the day."""

    def __init__(self) -> None:
        super().__init__("429 Too Many Requests: quota exceeded for this key")


class ServerError(RuntimeError):
    """A provider having a bad minute, which the next one could answer."""

    def __init__(self) -> None:
        super().__init__("503 Service Unavailable")


class WrongRegion(RuntimeError):
    """What the live demo met, word for word, when it first ran in Singapore.

    The message is the real one. It is here verbatim because the bug this class exists to
    pin was a *classification* bug — the chain read this as a refused request, raised, and
    never tried the second key or the template — and a paraphrase could stop matching while
    the real message still did not.
    """

    def __init__(self) -> None:
        super().__init__(
            "400 FAILED_PRECONDITION. {'error': {'code': 400, 'message': 'User location "
            "is not supported for the API use.', 'status': 'FAILED_PRECONDITION'}}"
        )


class BadKey(RuntimeError):
    """A key the provider will not accept: wrong, revoked or expired."""

    def __init__(self) -> None:
        super().__init__("401 UNAUTHENTICATED: API key not valid. Please pass a valid API key.")


class Forbidden(RuntimeError):
    """A key that exists and may not do this, which another key may be allowed to do."""

    def __init__(self) -> None:
        super().__init__(
            "403 PERMISSION_DENIED: Generative Language API has not been used in project "
            "12345 before or it is disabled."
        )


def chain_settings(**overrides: Any) -> Settings:
    """Settings with every key cleared, so only what a test sets is configured."""
    base: dict[str, Any] = {
        "LLM_PROVIDER": "fake",
        "LLM_MODEL": "fake-model",
        "LLM_MODE": "live",
        "LLM_PROVIDER_CHAIN": "",
        "LLM_FALLBACK_PROVIDER": None,
        "LLM_FALLBACK_MODEL": "",
        "GEMINI_API_KEY": None,
        "GEMINI_API_KEY_2": None,
        "GROQ_API_KEY": None,
        "GROQ_API_KEY_2": None,
        "ANTHROPIC_API_KEY": None,
        "OPENAI_API_KEY": None,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[arg-type]


async def _no_sleep(self: Any, attempt: int) -> None:
    """No backoff, so the retry paths run at test speed."""
    return None


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test here exercises retries; none of them should wait for one."""
    monkeypatch.setattr(
        "sds_agent.llm.client.LLMClient._sleep_before_retry", _no_sleep, raising=True
    )


def ask(llm: LLMClient) -> Answer:
    """One structured call."""
    return asyncio.run(
        llm.structured([{"role": "user", "content": "write"}], Answer, prompt_version="v1")
    )


def wired(settings: Settings, models: list[Any], tmp_path: Any) -> LLMClient:
    """A client whose chain links are backed by the given fakes, in chain order.

    The chat models are injected by link index, which is how a chain of real providers is
    tested without a key: each link gets its own scripted model, and the client never
    discovers that none of them is a real SDK.
    """
    client = LLMClient(settings=settings, cache_dir=tmp_path / "cache")
    client.links()
    for index, model in enumerate(models):
        client._models[index] = model
    return client


# ------------------------------------------------------------------------------------------
# Building the chain
# ------------------------------------------------------------------------------------------


def test_the_chain_tries_both_key_slots_of_each_provider_then_the_next_provider() -> None:
    """gemini key 1 → gemini key 2 → groq key 1 → groq key 2 → template."""
    settings = chain_settings(
        LLM_PROVIDER_CHAIN="gemini,groq,template",
        GEMINI_API_KEY="a",
        GEMINI_API_KEY_2="b",
        GROQ_API_KEY="c",
        GROQ_API_KEY_2="d",
    )

    links, skipped = configured_chain(settings)

    assert [link.label for link in links] == [
        "gemini (key 1)",
        "gemini (key 2)",
        "groq (key 1)",
        "groq (key 2)",
        "template",
    ]
    assert skipped == []
    assert links[-1].is_template, "the chain always ends in the link that cannot fail"


def test_a_slot_with_no_key_is_skipped_by_name_and_never_by_value() -> None:
    """Configuration, not failure: it is reported once and costs no attempt."""
    settings = chain_settings(
        LLM_PROVIDER_CHAIN="gemini,groq", GEMINI_API_KEY="only-the-first", GROQ_API_KEY_2="z"
    )

    links, skipped = configured_chain(settings)

    assert [link.label for link in links] == ["gemini (key 1)", "groq (key 2)", "template"]
    assert skipped == ["gemini key 2: not configured", "groq key 1: not configured"]
    for line in skipped:
        assert "only-the-first" not in line and "z" not in line.split(":")[0]


def test_a_link_never_carries_its_key_into_a_repr_or_a_log_line() -> None:
    """A traceback, a log line and a debugger all reach for ``repr``. None may find a key."""
    link = Link(provider="gemini", slot=1, model="m", key="super-secret-value")

    assert "super-secret-value" not in repr(link)
    assert "super-secret-value" not in link.label
    assert link.key_var == "GEMINI_API_KEY"


def test_the_old_two_provider_settings_still_describe_a_chain() -> None:
    """``LLM_FALLBACK_PROVIDER`` keeps working, so no existing .env has to be migrated."""
    settings = chain_settings(
        LLM_PROVIDER="gemini",
        LLM_MODEL="gemini-model",
        LLM_FALLBACK_PROVIDER="groq",
        LLM_FALLBACK_MODEL="groq-model",
        GEMINI_API_KEY="a",
        GROQ_API_KEY="b",
    )

    links, _ = configured_chain(settings)

    assert [(link.label, link.model) for link in links] == [
        ("gemini (key 1)", "gemini-model"),
        ("groq (key 1)", "groq-model"),
        ("template", ""),
    ]


# ------------------------------------------------------------------------------------------
# Walking the chain
# ------------------------------------------------------------------------------------------


def test_key_1_being_rate_limited_hands_over_to_key_2(tmp_path) -> None:
    """The first scenario the chain exists for: one key's daily quota is gone."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    spent = FakeChatModel(answers=[RateLimit()])
    second = FakeChatModel(answers=[Answer(text="from the second key")])
    llm = wired(settings, [spent, second], tmp_path)

    assert ask(llm).text == "from the second key"
    assert spent.call_count == MAX_ATTEMPTS, "the spent key is retried before it is left"
    assert second.call_count == 1
    record = llm.records[0]
    assert record.fell_back is True
    assert "quota reached" in record.fallback_reason


def test_both_gemini_keys_failing_hands_over_to_the_next_provider(tmp_path) -> None:
    """Two slots spent is a provider spent, and the chain moves to the next vendor."""
    settings = chain_settings(
        LLM_PROVIDER_CHAIN="gemini,fake", GEMINI_API_KEY="a", GEMINI_API_KEY_2="b"
    )
    first = FakeChatModel(answers=[RateLimit()])
    second = FakeChatModel(answers=[RateLimit()])
    third = FakeChatModel(answers=[Answer(text="from the next provider")])
    llm = wired(settings, [first, second, third], tmp_path)

    assert ask(llm).text == "from the next provider"
    record = llm.records[0]
    assert record.provider == "fake"
    assert "gemini (key 1) quota reached" in record.fallback_reason
    assert "gemini (key 2) quota reached" in record.fallback_reason


def test_every_link_failing_raises_the_exhausted_signal_the_template_absorbs(
    tmp_path,
) -> None:
    """The client cannot build templated prose, so it says "no key could answer" instead."""
    settings = chain_settings(
        LLM_PROVIDER_CHAIN="gemini,groq",
        GEMINI_API_KEY="KEYVALUE-G1",
        GEMINI_API_KEY_2="KEYVALUE-G2",
        GROQ_API_KEY="KEYVALUE-Q1",
        GROQ_API_KEY_2="KEYVALUE-Q2",
    )
    models = [FakeChatModel(answers=[RateLimit()]) for _ in range(4)]
    llm = wired(settings, models, tmp_path)

    with pytest.raises(AllProvidersExhausted) as raised:
        ask(llm)

    assert all(model.call_count == MAX_ATTEMPTS for model in models), "all four were tried"
    for label in ("gemini (key 1)", "gemini (key 2)", "groq (key 1)", "groq (key 2)"):
        assert label in raised.value.reason
    assert "KEYVALUE" not in raised.value.reason, "no key value reaches the reason"


def test_a_model_that_cannot_produce_the_shape_hands_over_to_one_that_can(
    tmp_path,
) -> None:
    """Unusable output is the provider failing, so the next link gets a turn.

    The first model is asked twice — its answer, then a repair with the validation error
    quoted back — and when the second is wrong too it has shown it cannot hold this schema.
    That is a fact about the model, not about our question, so the chain moves on.
    """
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    cannot = FakeChatModel(answers=[{"not_the_field": "x"}, {"still_wrong": "x"}])
    can = FakeChatModel(answers=[Answer(text="from the next link")])
    llm = wired(settings, [cannot, can], tmp_path)

    assert ask(llm).text == "from the next link"
    assert cannot.call_count == 2, "asked once and repaired once, never a third time"
    assert llm.records[0].fallback_reason == "fake returned unusable output"


def test_a_truncated_tool_call_hands_over_rather_than_failing_the_run(tmp_path) -> None:
    """Groq's ``tool_use_failed``, which is what prompted this path.

    ``openai/gpt-oss-20b`` cut its tool call off mid-string on the section schemas. The
    provider reports it as an HTTP 400, which reads like a refused request and would
    otherwise be raised — but the question was accepted and it is the answer that is
    broken, so another model is worth asking.
    """
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    truncated = FakeChatModel(
        answers=[
            RuntimeError(
                "Error code: 400 - {'error': {'code': 'tool_use_failed', 'message': "
                "'Failed to parse tool call arguments as JSON', 'failed_generation': "
                '\'{"name": "Answer", "arguments": {"text":\'}}'
            )
        ]
    )
    better = FakeChatModel(answers=[Answer(text="from the next link")])
    llm = wired(settings, [truncated, better], tmp_path)

    assert ask(llm).text == "from the next link"
    assert truncated.call_count == 1, "not retried: the same model would truncate again"
    assert llm.records[0].fallback_reason == "fake returned unusable output"


def test_unusable_output_falls_all_the_way_through_to_the_template(tmp_path) -> None:
    """Every link answering unusably is still a finished run, not a failed one."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    both = [
        FakeChatModel(answers=[{"wrong": 1}, {"wrong": 2}]),
        FakeChatModel(answers=[{"wrong": 1}, {"wrong": 2}]),
    ]
    llm = wired(settings, both, tmp_path)

    with pytest.raises(AllProvidersExhausted) as raised:
        ask(llm)

    assert raised.value.reason.count("returned unusable output") == 2
    assert all(model.call_count == 2 for model in both)


def test_unusable_output_does_not_put_the_key_in_cooldown(tmp_path) -> None:
    """The quota is untouched: the model answered, it just answered badly."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="gemini", GEMINI_API_KEY="k")
    llm = wired(settings, [FakeChatModel(answers=[{"wrong": 1}, {"wrong": 2}])], tmp_path)

    with pytest.raises(AllProvidersExhausted):
        ask(llm)

    assert llm.cooldowns.resting(llm.links()[0]) is False


def test_a_bug_in_our_own_code_is_never_routed_around(tmp_path) -> None:
    """The other side of it, and the one that matters.

    A ``ValidationError`` raised anywhere but over a provider's answer is ours — something
    built a model wrongly. Falling back would ask the next provider the same malformed
    question and bury the bug under whatever came back.
    """
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")

    class OurBug(FakeChatModel):
        """Stands in for our own code raising while a call is in flight."""

        def with_structured_output(self, schema: type) -> Any:
            Answer.model_validate({"text": None})  # a model we built wrongly
            raise AssertionError("unreachable")  # pragma: no cover

    never = FakeChatModel(answers=[Answer(text="must not be reached")])
    llm = wired(settings, [OurBug(answers=[]), never], tmp_path)

    with pytest.raises(LLMError, match="constructed wrongly on our side"):
        ask(llm)

    assert never.call_count == 0, "our bug must not be answered by another provider"


@pytest.mark.parametrize(
    "error",
    [
        TypeError("build_messages() missing 1 required positional argument"),
        AttributeError("'NoneType' object has no attribute 'classification'"),
        KeyError("prompt_version"),
    ],
)
def test_an_error_that_is_not_a_model_response_still_raises(error: BaseException, tmp_path) -> None:
    """Prompt building, a typo, a ``None`` where an object was expected — all ours."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    never = FakeChatModel(answers=[Answer(text="must not be reached")])
    llm = wired(settings, [FakeChatModel(answers=[error]), never], tmp_path)

    with pytest.raises(LLMError, match="non-recoverable"):
        ask(llm)

    assert never.call_count == 0


def test_a_refused_request_is_not_a_reason_to_try_another_key(tmp_path) -> None:
    """A 400 is the question being wrong. Another credential would be asked the same one."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    refusing = FakeChatModel(answers=[ValueError("400 invalid_request_error: bad argument")])
    never = FakeChatModel(answers=[Answer(text="must not be reached")])
    llm = wired(settings, [refusing, never], tmp_path)

    with pytest.raises(LLMError, match="non-recoverable"):
        ask(llm)

    assert never.call_count == 0


@pytest.mark.parametrize(
    ("error", "switchable", "why"),
    [
        (RateLimit(), True, "a spent quota is exactly what the next key is for"),
        (ServerError(), True, "a 5xx is the provider, not the request"),
        (TimeoutError("timed out"), True, "a timeout says nothing about the question"),
        (ConnectionError("connection refused"), True, "nor does a refused connection"),
        (
            RuntimeError("400 tool_use_failed: Failed to parse tool call arguments as JSON"),
            True,
            "the question was accepted; it is the answer that is broken",
        ),
        (
            WrongRegion(),
            True,
            "the Singapore failure: another key may be in a region the provider serves",
        ),
        (BadKey(), True, "a key the provider rejects is not a question the next one shares"),
        (Forbidden(), True, "nor is an API this project has not enabled"),
        (ValueError("400 invalid argument"), False, "a bad request stays bad"),
        (KeyError("some bug of ours"), False, "our own bugs must surface"),
    ],
)
def test_only_a_credential_fixable_failure_moves_to_the_next_link(
    error: BaseException, switchable: bool, why: str
) -> None:
    """The whole of the judgement, stated once."""
    assert is_switchable(error) is switchable, why


def test_a_validation_error_is_never_switchable() -> None:
    """Stated separately because it is the one that would do real damage."""
    with pytest.raises(ValidationError) as raised:
        Answer.model_validate({"wrong": 1})

    assert is_switchable(raised.value) is False


# ------------------------------------------------------------------------------------------
# Cooldown
# ------------------------------------------------------------------------------------------


def test_a_key_refused_for_quota_is_set_aside_rather_than_asked_again(tmp_path) -> None:
    """The second section does not rediscover the first section's spent quota."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    spent = FakeChatModel(answers=[RateLimit()])
    second = FakeChatModel(answers=[Answer(text="ok")])
    llm = wired(settings, [spent, second], tmp_path)

    ask(llm)
    calls_after_first = spent.call_count
    ask(llm)

    assert calls_after_first == MAX_ATTEMPTS
    assert spent.call_count == calls_after_first, "the spent key was not asked a second time"
    assert second.call_count == 2


def test_the_cooldown_is_per_key_and_expires() -> None:
    """One key resting does not rest another, and it comes back when the time is up."""
    first = Link(provider="gemini", slot=1)
    second = Link(provider="gemini", slot=2)
    cooldowns = Cooldowns(seconds=60.0)

    cooldowns.start(first)

    assert cooldowns.resting(first) is True
    assert cooldowns.resting(second) is False, "slot 2 has its own quota"
    assert cooldowns.resting(first, now=time.monotonic() + 61.0) is False


def test_the_template_link_is_never_held_back_by_a_cooldown() -> None:
    """It needs no credential, so there is nothing about it that could be spent."""
    template = Link(provider="template")
    cooldowns = Cooldowns()
    cooldowns.start(template)

    assert list(cooldowns.available([template])) == [template]


def test_the_cooldown_is_a_minute_by_default() -> None:
    """Long enough for a per-minute limit to clear, short enough not to strand a key."""
    assert COOLDOWN_SECONDS == 60.0


# ------------------------------------------------------------------------------------------
# What the manifest is told
# ------------------------------------------------------------------------------------------


def test_the_manifest_records_the_provider_and_the_key_slot_that_answered(tmp_path) -> None:
    """ "gemini" is not a provenance when two keys are configured; "gemini (key 2)" is."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="gemini", GEMINI_API_KEY="a", GEMINI_API_KEY_2="b")
    llm = wired(
        settings,
        [FakeChatModel(answers=[RateLimit()]), FakeChatModel(answers=[Answer(text="ok")])],
        tmp_path,
    )

    ask(llm)

    assert llm.manifest_models() == {"Answer": "gemini (key 2)/fake-model"}
    assert llm.records[0].key_slot == 2
    assert llm.records[0].label == "gemini (key 2)"


def test_the_reason_for_falling_back_names_the_links_but_holds_no_key(tmp_path) -> None:
    """A reason printed in a manifest, a sheet and a public page must be safe to print."""
    settings = chain_settings(
        LLM_PROVIDER_CHAIN="gemini", GEMINI_API_KEY="SECRET-ONE", GEMINI_API_KEY_2="SECRET-TWO"
    )
    llm = wired(
        settings,
        [FakeChatModel(answers=[RateLimit()]), FakeChatModel(answers=[Answer(text="ok")])],
        tmp_path,
    )

    ask(llm)
    reason = llm.records[0].fallback_reason

    assert reason == "gemini (key 1) quota reached"
    assert "SECRET-ONE" not in reason and "SECRET-TWO" not in reason


# ------------------------------------------------------------------------------------------
# The template link, at the agent that can build it
# ------------------------------------------------------------------------------------------


def test_a_section_agent_falls_back_to_templated_prose_and_says_that_it_did(
    tmp_path,
) -> None:
    """The last link of the chain, where it is actually reachable.

    The client cannot produce templated prose — it has no idea what a Section 4 looks like —
    so it raises :class:`AllProvidersExhausted` and the agent, which does know, absorbs it.
    The run finishes, and the manifest says the prose was templated and why, which is the
    whole difference between a fallback and a cover-up.
    """
    from sds_agent.agents.sections import TEMPLATE_PROVIDER, EmergencyResponseAgent

    settings = chain_settings(LLM_PROVIDER_CHAIN="gemini", GEMINI_API_KEY="k")
    llm = wired(settings, [FakeChatModel(answers=[RateLimit()])], tmp_path)
    agent = EmergencyResponseAgent(client=llm)

    written = agent._prose(_context(), [], None)

    assert written is not None, "the run finished rather than failing on a spent quota"
    assert llm.records[-1].provider == TEMPLATE_PROVIDER
    assert llm.records[-1].fell_back is True
    assert "gemini (key 1) quota reached" in llm.records[-1].fallback_reason
    assert llm.manifest_models()["EmergencyResponseOutput"].startswith("template/")


def _context() -> Any:
    """The smallest mixture context a template builder needs.

    An unclassified mixture: the point of the test is the fallback path, not the prose, and
    the template builders answer for an empty classification as readily as a full one.
    """
    from sds_agent.agents.context import MixtureContext
    from sds_agent.models import (
        Component,
        LabelElements,
        MixtureClassification,
        MixtureInput,
    )

    return MixtureContext(
        classification=MixtureClassification(
            rule_pack="un-ghs-rev11-clp-aligned", hazards=[], label=LabelElements()
        ),
        mixture=MixtureInput(components=[Component(iupac_name="oxidane", concentration_pct=100.0)]),
        substances={},
    )


# ------------------------------------------------------------------------------------------
# A credential the provider will not accept
# ------------------------------------------------------------------------------------------
#
# The live demo's first deployment ran in Singapore, where Gemini answered every call with
# ``400 FAILED_PRECONDITION: User location is not supported for the API use.`` There is no
# transport fault in that and no quota, so ``is_switchable`` said no: the chain raised, the
# second key and the template were never reached, and the run ended with nothing on the page
# but "Run finished — unknown". These are that failure, and the three like it.


def test_a_region_the_provider_does_not_serve_hands_over_to_the_next_key(tmp_path) -> None:
    """The Singapore failure. Key 2 may be in a project the provider does serve."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="gemini", GEMINI_API_KEY="a", GEMINI_API_KEY_2="b")
    refused = FakeChatModel(answers=[WrongRegion()])
    elsewhere = FakeChatModel(answers=[Answer(text="from the second key")])
    llm = wired(settings, [refused, elsewhere], tmp_path)

    assert ask(llm).text == "from the second key"
    assert refused.call_count == 1, "not retried: the region will not have changed"
    record = llm.records[0]
    assert record.fell_back is True
    assert record.fallback_reason == "gemini (key 1) location not supported by the provider"


def test_both_keys_in_the_wrong_region_fall_through_to_the_template(tmp_path) -> None:
    """The whole point of the chain ending in something that cannot fail.

    ``AllProvidersExhausted`` is the signal the section agents absorb by writing templated
    prose, so this is the difference between the demo showing a sheet and showing an error.
    """
    settings = chain_settings(
        LLM_PROVIDER_CHAIN="gemini", GEMINI_API_KEY="KEYVALUE-1", GEMINI_API_KEY_2="KEYVALUE-2"
    )
    models = [FakeChatModel(answers=[WrongRegion()]) for _ in range(2)]
    llm = wired(settings, models, tmp_path)

    with pytest.raises(AllProvidersExhausted) as raised:
        ask(llm)

    assert "gemini (key 1) location not supported by the provider" in raised.value.reason
    assert "gemini (key 2) location not supported by the provider" in raised.value.reason
    assert "KEYVALUE" not in raised.value.reason, "no key value reaches the reason"
    assert "FAILED_PRECONDITION" not in raised.value.reason, "nor does the provider's text"


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (BadKey(), "credential rejected by the provider"),
        (Forbidden(), "the provider's API is not enabled for this key"),
    ],
)
def test_a_rejected_credential_hands_over_to_the_next_link(
    error: BaseException, reason: str, tmp_path
) -> None:
    """401 and 403 are about the key, and the next link has a different one."""
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    rejected = FakeChatModel(answers=[error])
    accepted = FakeChatModel(answers=[Answer(text="from the next link")])
    llm = wired(settings, [rejected, accepted], tmp_path)

    assert ask(llm).text == "from the next link"
    assert rejected.call_count == 1, "a rejected key is not worth three more attempts"
    assert llm.records[0].fallback_reason == f"fake {reason}"


def test_a_refused_key_is_set_aside_for_good_and_never_asked_again(tmp_path) -> None:
    """A region is not a quota: there is nothing to wait sixty seconds for.

    Sixteen sections and an audit mean a dozen calls per run, and every one of them paying a
    round trip to rediscover a refusal that cannot change is both slow and pointless. So the
    link leaves the chain for the life of the process after the first refusal.
    """
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    refused = FakeChatModel(answers=[WrongRegion()])
    working = FakeChatModel(answers=[Answer(text="one"), Answer(text="two"), Answer(text="three")])
    llm = wired(settings, [refused, working], tmp_path)

    for _ in range(3):
        ask(llm)

    assert refused.call_count == 1, "asked once, ever"
    assert working.call_count == 3
    assert llm.cooldowns.disabled(llm.links()[0]) == "location not supported by the provider"


def test_a_refused_key_starts_no_cooldown(tmp_path) -> None:
    """Set aside permanently, which is a different mechanism from resting.

    It matters because the two have opposite recoveries: a cooldown expires and the link
    comes back, and this one must not. Asserting ``resting`` is false is asserting that the
    link cannot return at second sixty-one.
    """
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    llm = wired(
        settings,
        [FakeChatModel(answers=[WrongRegion()]), FakeChatModel(answers=[Answer(text="ok")])],
        tmp_path,
    )

    ask(llm)

    link = llm.links()[0]
    assert llm.cooldowns.resting(link) is False, "no cooldown was started"
    assert llm.cooldowns.resting(link, now=time.monotonic() + COOLDOWN_SECONDS + 1) is False
    assert llm.cooldowns.disabled(link), "it is out of the chain by the other mechanism"


def test_every_key_being_refused_says_so_rather_than_blaming_the_configuration(
    tmp_path,
) -> None:
    """An operator reading the reason must be sent to the right thing.

    "No provider key is configured" would send them to look at a key that is there, is
    spelled correctly and is working elsewhere. The region is the fault, and the reason says
    which keys were set aside and why.
    """
    settings = chain_settings(LLM_PROVIDER_CHAIN="fake,fake")
    llm = wired(
        settings,
        [FakeChatModel(answers=[WrongRegion()]), FakeChatModel(answers=[WrongRegion()])],
        tmp_path,
    )

    with pytest.raises(AllProvidersExhausted):
        ask(llm)
    with pytest.raises(AllProvidersExhausted) as again:
        ask(llm)  # the second call finds the chain already empty, which is the point

    assert "refused by its provider and is set aside" in again.value.reason
    assert "not configured" not in again.value.reason


def test_the_refusal_is_logged_once_and_without_the_key(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """Once per link per process — and by variable name, never by value.

    A line per call would be a dozen identical warnings per run for the life of the server,
    which is how a log stops being read.
    """
    settings = chain_settings(LLM_PROVIDER_CHAIN="gemini", GEMINI_API_KEY="AIzaSECRETVALUE")
    llm = wired(settings, [FakeChatModel(answers=[WrongRegion(), WrongRegion()])], tmp_path)

    with caplog.at_level("WARNING", logger="sds_agent.llm.client"):
        for _ in range(2):
            with pytest.raises(AllProvidersExhausted):
                ask(llm)

    set_aside = [record for record in caplog.records if "set aside" in record.getMessage()]
    assert len(set_aside) == 1, [record.getMessage() for record in set_aside]
    message = set_aside[0].getMessage()
    assert "gemini (key 1)" in message and "GEMINI_API_KEY" in message
    assert "AIzaSECRETVALUE" not in message
    assert "SECRET" not in message
