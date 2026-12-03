"""One way to ask an LLM for a Pydantic model, whichever provider is configured.

Everything a caller needs is in :meth:`LLMClient.structured`: it returns a validated model or
raises. Between those two outcomes it handles the four things that go wrong in practice —

* **the answer does not fit the schema**, so it asks again once with the validation error
  quoted, which is far more effective than a bare retry;
* **the provider is rate-limited or broken**, so it backs off with jitter up to four attempts;
* **the provider stays broken**, so it moves to the fallback provider if one is configured;
* **nothing works**, so it raises rather than inventing a result.

Concurrency is limited by :class:`CallGate` rather than by an asyncio primitive, because one
client is shared by agents that LangGraph runs on separate threads with separate event loops.

Every call is recorded — provider, model, prompt version, whether the cache answered it — and
the records go into the run manifest, so a finished document says what produced its prose.
"""

import asyncio
import logging
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from sds_agent.config import Settings
from sds_agent.llm.cache import ReplayMiss, ResponseCache, cache_key
from sds_agent.llm.chain import (
    Cooldowns,
    Link,
    config_error_reason,
    configured_chain,
    is_quota,
    is_switchable,
    is_unusable_output,
)
from sds_agent.llm.providers import LLMConfigurationError, build_chat_model

MAX_ATTEMPTS = 4
"""Attempts per provider before the fallback is tried."""

BASE_BACKOFF_SECONDS = 0.5
MAX_BACKOFF_SECONDS = 8.0

RETRYABLE_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "500",
    "502",
    "503",
    "504",
    "overloaded",
    "timeout",
    "temporarily unavailable",
)
"""Signals that a failure is worth retrying.

Each provider SDK raises its own exception types, and depending on all five would couple this
module to all five. The message is what they have in common.
"""

ModelT = TypeVar("ModelT", bound=BaseModel)

LOGGER = logging.getLogger(__name__)


def _why(error: BaseException) -> str:
    """Why one link was left, in a few words and with no provider text pasted in.

    Deliberately not the exception's message: those carry request ids, URLs and sometimes the
    request body, and a reason printed in a manifest, a sheet and a public UI must be safe to
    print. "quota reached" is what the reader needs.
    """
    configuration = config_error_reason(error)
    if configuration:
        return configuration
    if is_quota(error):
        return "quota reached"
    if is_unusable_output(error):
        return "returned unusable output"
    return f"unavailable ({type(error).__name__})"


class CallGate:
    """At most ``limit`` provider calls in flight at once, across threads and event loops.

    Not an ``asyncio.Semaphore``, and that is the whole point. LangGraph runs the three prose
    agents in one superstep on separate threads, and ``agents.sections.run_async`` gives each
    thread its own event loop, so one client's semaphore would be awaited from three loops at
    once. An asyncio primitive cannot do that: a waiter parks on a future belonging to its own
    loop, and the release comes from a different loop, which has no safe way to wake it. With
    three agents and a limit of two the third agent waited forever.

    A ``threading.BoundedSemaphore`` is loop-agnostic and thread-safe, which is exactly the
    guarantee needed. What remains is how to wait for it without blocking an event loop, and
    the answer here is to never block at all: the slot is taken with a non-blocking acquire,
    and a caller that cannot have one sleeps on its own loop and tries again.

    **Why polling rather than a blocking acquire on a worker thread.** Waiting inside
    ``asyncio.to_thread(semaphore.acquire)`` reads better and leaks a slot. Cancelling the
    awaiting task — which #14 does when an SSE client disconnects, and which any timeout does
    — cancels the *future*, not the thread: the worker stays blocked in ``acquire``, takes the
    slot when one is freed, and nothing ever releases it, because the ``async with`` that
    would have released it was cancelled before it began. The limit then shrinks by one for
    the life of the process, and the worker is lost too. Polling has no such window. The only
    statement between a successful acquire and returning to the caller is ``return``, with no
    await in between, so there is no point at which a cancelled caller can be holding a slot;
    from there the ``async with`` guarantees :meth:`__aexit__`.

    The costs are real and small. A waiting call wakes every ``POLL_SECONDS`` instead of being
    woken the instant a slot frees, which adds up to that much latency to a provider call
    measured in seconds; and polling is not first-come-first-served, so with far more waiters
    than slots one could in principle be passed over repeatedly. With a handful of callers per
    client and multi-second calls, neither is worth the leak.

    A per-loop semaphore would also have avoided the original deadlock and is not acceptable:
    three loops would each hold a full allowance, so ``LLM_MAX_CONCURRENCY=2`` would permit
    six concurrent calls and the limit would silently stop being the limit.
    """

    POLL_SECONDS = 0.02
    """How often a waiting call re-checks for a free slot."""

    def __init__(self, limit: int) -> None:
        self.limit = max(1, limit)
        self._semaphore = threading.BoundedSemaphore(self.limit)

    async def __aenter__(self) -> "CallGate":
        """Take a slot, yielding to the loop until one is free.

        Cancellation is delivered inside the sleep, where this call holds nothing.
        """
        while not self._semaphore.acquire(blocking=False):
            await asyncio.sleep(self.POLL_SECONDS)
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Give the slot back, whether the call succeeded or raised."""
        self._semaphore.release()


class LLMError(RuntimeError):
    """A call could not be completed."""


class UnusableOutput(LLMError):
    """The provider answered, and the answer cannot be used.

    Raised only from :meth:`LLMClient._ask`, and only once a model has failed the schema
    twice — its first answer and the repair attempt that quoted the validation error back to
    it. At that point the model has shown it cannot produce this shape, which is a fact about
    the model and not about our schema, so the chain may move to one that can.

    **Why a distinct type rather than letting the ValidationError through.** Both a model
    answering wrongly and our own code building a model wrongly raise ``ValidationError``,
    and they need opposite handling: the first should fall back, the second must surface or
    the fallback becomes a place for bugs to hide. The type is the only thing that can tell
    them apart, because the exception is otherwise identical — so the conversion happens
    exactly at the point where we know the value came from a provider.
    """


class AllProvidersExhausted(LLMError):
    """Every credentialled link failed for a reason a credential could not fix.

    Distinct from :class:`LLMError` because the caller's answer is different: this one says
    "no key could answer", which the template link exists to absorb, whereas a plain
    ``LLMError`` says the question itself was refused and must surface. A caller that has a
    deterministic way to produce the same shape — a section agent does — catches this and
    uses it, and the run finishes with its provenance recorded as templated.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
        """Why every link was left, in the words the manifest and the UI will show."""


def is_retryable(error: BaseException) -> bool:
    """True when an error looks transient rather than a bad request."""
    text = f"{type(error).__name__} {error}".casefold()
    return any(marker in text for marker in RETRYABLE_MARKERS)


@dataclass
class LLMCallRecord:
    """What one completed call used, for the run manifest."""

    provider: str
    model: str
    prompt_version: str
    schema_name: str
    cache_hit: bool
    attempts: int = 1
    fell_back: bool = False
    repaired: bool = False
    """True when the first answer failed validation and the retry fixed it."""

    key_slot: int = 0
    """Which key slot answered. ``0`` for the template link and for a cache hit."""

    fallback_reason: str = ""
    """Why the earlier links were left, if any were. Never contains a key."""

    @property
    def label(self) -> str:
        """``gemini (key 1)`` — the provider *and* the credential that answered.

        Two keys for one provider are two quotas, so "gemini" alone does not say which was
        spent when a reader comes to ask why the run fell back.
        """
        if self.key_slot <= 0:
            return self.provider
        return f"{self.provider} (key {self.key_slot})"


@dataclass
class LLMClient:
    """Asks a provider for structured output, with caching, backoff and a fallback."""

    settings: Settings = field(default_factory=Settings)
    cache_dir: Path | str | None = None
    """Where to cache. None means ``LLM_CACHE_DIR``, which is the ordinary case.

    Passed explicitly by the tests, and by anything that needs a cache of its own; left unset,
    the setting decides, so ``LLM_CACHE_DIR=eval/llm_cache`` works without a copy step.
    """

    chat_model: Any = None
    """An already-built chat model. Tests pass a fake; otherwise one is built on demand."""

    fallback_chat_model: Any = None
    records: list[LLMCallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Prepare the cache, the concurrency limit and the per-link cooldowns."""
        self.cache = ResponseCache(
            self.cache_dir if self.cache_dir is not None else self.settings.LLM_CACHE_DIR
        )
        self._gate = CallGate(self.settings.LLM_MAX_CONCURRENCY)
        self.cooldowns = Cooldowns()
        self._links: list[Link] | None = None
        self._skipped: list[str] = []
        self._models: dict[int, Any] = {}

    # ----------------------------------------------------------------------------------
    # Providers
    # ----------------------------------------------------------------------------------

    @property
    def provider(self) -> str:
        """The configured primary provider."""
        return self.settings.LLM_PROVIDER

    @property
    def model(self) -> str:
        """The configured primary model."""
        return self.settings.LLM_MODEL

    def links(self) -> list[Link]:
        """The chain to try, built once per client and kept.

        Built once because the skip lines ("gemini key 2: not configured") belong at
        start-up, not on every call, and because a chat model is worth reusing across the
        sections one agent writes.
        """
        if self._links is None:
            self._links, self._skipped = configured_chain(self.settings)
            for line in self._skipped:
                LOGGER.info("provider chain: %s", line)
            LOGGER.info(
                "provider chain: %s",
                " \u2192 ".join(link.label for link in self._links),
            )
        return self._links

    @property
    def skipped(self) -> list[str]:
        """The links left out for want of a key, by variable name and never by value."""
        self.links()
        return list(self._skipped)

    def _chat_model(self, link: Link) -> Any:
        """The chat model for one link, built on first use and reused after.

        Keyed on the link's position, not on its provider name: a chain may hold the same
        provider twice — two key slots, or the two stand-in models the fallback tests inject
        — and a cache keyed on the name alone would hand the second link the first one's
        model, making the fallback untestable and the second key unreachable.

        ``chat_model`` and ``fallback_chat_model`` still answer for the first two links,
        which is how every existing caller injects a fake; that is why none of them changed.
        """
        if link.is_template:  # pragma: no cover - the template link is never invoked
            raise LLMConfigurationError("the template link makes no provider call")
        cached = self._models.get(link.index)
        if cached is not None:
            return cached
        injected = (self.chat_model, self.fallback_chat_model)
        given = injected[link.index] if link.index < len(injected) else None
        built = given or build_chat_model(
            link.provider, link.model, self.settings, api_key=link.key
        )
        self._models[link.index] = built
        return built

    # ----------------------------------------------------------------------------------
    # The call
    # ----------------------------------------------------------------------------------

    async def structured(
        self,
        messages: Sequence[dict[str, str]],
        schema: type[ModelT],
        *,
        prompt_version: str,
    ) -> ModelT:
        """Ask for one instance of ``schema``.

        The cache is consulted before any provider, and written after a successful call, so a
        rerun of the same prompt costs nothing and an evaluation can be replayed exactly.
        """
        payload = [dict(message) for message in messages]
        key = cache_key(
            provider=self.provider,
            model=self.model,
            prompt_version=prompt_version,
            messages=payload,
            schema_name=schema.__name__,
        )
        mode = self.settings.LLM_MODE

        if mode in ("cached", "replay"):
            cached = self.cache.get(key)
            if cached is not None:
                self.records.append(
                    LLMCallRecord(
                        provider=self.provider,
                        model=self.model,
                        prompt_version=prompt_version,
                        schema_name=schema.__name__,
                        cache_hit=True,
                        attempts=0,
                    )
                )
                return schema.model_validate(cached)
            if mode == "replay":
                raise ReplayMiss(
                    f"no cached response for {schema.__name__} from {self.provider}/"
                    f"{self.model} at prompt version {prompt_version}. "
                    "LLM_MODE=replay never calls a provider; run once with "
                    "LLM_MODE=cached to record it."
                )

        async with self._gate:
            result, record = await self._call_with_retries(payload, schema, prompt_version)

        self.cache.put(
            key,
            result.model_dump(mode="json"),
            provider=record.provider,
            model=record.model,
            prompt_version=prompt_version,
            schema=schema.__name__,
        )
        self.records.append(record)
        return result

    async def _call_with_retries(
        self,
        messages: list[dict[str, str]],
        schema: type[ModelT],
        prompt_version: str,
    ) -> tuple[ModelT, LLMCallRecord]:
        """Walk the chain: each credentialled link in turn, then raise for the template.

        A link is tried up to :data:`MAX_ATTEMPTS` times for a fault that may pass, and left
        once those are spent or once the failure is plainly not transient. A link abandoned
        over a quota is also put in cooldown, so the *next* section does not rediscover the
        same refusal: within one call a 429 is still worth a backed-off retry, because a
        per-minute limit often clears in seconds, but across a run it means the free tier is
        gone and the chain should move on.

        A :class:`~pydantic.ValidationError` is never a reason to move on. The next provider
        would be asked the same malformed question, and a bug of ours would come back as
        somebody else's prose. It is raised, as it was before.
        """
        attempts = 0
        departures: list[str] = []
        last_error: BaseException | None = None
        first = True

        for link in self.cooldowns.available(self.links()):
            if link.is_template:
                break
            for attempt in range(1, MAX_ATTEMPTS + 1):
                attempts += 1
                try:
                    chat_model = self._chat_model(link)
                    result, repaired = await self._ask(chat_model, messages, schema)
                except ValidationError as error:
                    # Ours. A provider answering wrongly is converted to UnusableOutput at
                    # the point of validation, so a bare ValidationError arriving here was
                    # raised by our own code — building a model, not reading one — and the
                    # next provider would be asked the same malformed question.
                    raise LLMError(
                        f"{link.label}/{link.model}: a model was constructed wrongly on our "
                        f"side while asking for {schema.__name__}: {error}"
                    ) from error
                except Exception as error:  # noqa: BLE001 - provider SDKs raise their own types
                    last_error = error
                    if is_switchable(error):
                        # Unusable output is never retried on the same link: the model has
                        # already had its answer and a repair attempt, and asking a third
                        # time spends quota on the same failure. Nor is a refused
                        # credential, which will be refused again for the same reason.
                        configuration = config_error_reason(error)
                        spent = (
                            bool(configuration)
                            or is_unusable_output(error)
                            or not is_retryable(error)
                        )
                        if spent or attempt == MAX_ATTEMPTS:
                            if configuration:
                                self._set_aside(link, configuration)
                            elif is_quota(error):
                                # Spent, not unlucky: the rest of this run skips it rather
                                # than paying the same refusal on every section.
                                self.cooldowns.start(link)
                            departures.append(f"{link.label} {_why(error)}")
                            break
                        await self._sleep_before_retry(attempt)
                        continue
                    # Not ours to route around: a refused request, a bad argument, a bug.
                    raise LLMError(
                        f"{link.label}/{link.model} failed with a non-recoverable error: "
                        f"{type(error).__name__}: {error}"
                    ) from error
                return result, LLMCallRecord(
                    provider=link.provider,
                    model=link.model,
                    prompt_version=prompt_version,
                    schema_name=schema.__name__,
                    cache_hit=False,
                    attempts=attempts,
                    fell_back=not first,
                    repaired=repaired,
                    key_slot=link.slot,
                    fallback_reason="; ".join(departures),
                )
            first = False

        raise AllProvidersExhausted(
            f"every provider link failed after {attempts} attempt(s): "
            + ("; ".join(departures) or self._nothing_tried_reason(last_error))
        )

    def _set_aside(self, link: Link, reason: str) -> None:
        """Take one link out of the chain for good, and say so once.

        No cooldown, because there is nothing to wait for: a key the provider will not accept
        from this server — revoked, expired, or belonging to a project in a region the
        provider does not serve — reads exactly the same in sixty seconds. A cooldown would
        have it asked and refused again on every section of every run.

        Logged at warning level, once per link per process, by *label and reason*: the label
        names the provider and the key slot, which is what an operator needs to go and fix
        the right variable, and the reason is one of our own phrases. Neither can contain a
        credential — the key is kept out of ``Link``'s ``repr`` and the reason is built from
        :data:`~sds_agent.llm.chain.CONFIG_ERROR_REASONS` rather than from provider text.
        """
        if self.cooldowns.disable(link, reason):
            LOGGER.warning(
                "provider chain: %s is set aside for the life of this process — %s. "
                "The chain moves on; set a working key for %s to use it again.",
                link.label,
                reason,
                link.key_var,
            )

    def _nothing_tried_reason(self, last_error: BaseException | None) -> str:
        """Why no link was even attempted, which is not the same as every link failing.

        Three different situations read identically from a call site and need different
        answers from a reader: nothing is configured, everything configured is resting off a
        quota refusal, or something failed before a link was reached. Saying "no provider key
        is configured" for the middle one would send an operator to check a key that is
        there and working.
        """
        if last_error is not None:
            return f"{type(last_error).__name__}: {last_error}"
        credentialled = [link for link in self.links() if not link.is_template]
        if not credentialled:
            return "no provider key is configured"
        set_aside = [link.label for link in credentialled if self.cooldowns.disabled(link)]
        if len(set_aside) == len(credentialled):
            return (
                "every provider key was refused by its provider and is set aside "
                f"({', '.join(set_aside)})"
            )
        resting = [link.label for link in credentialled if self.cooldowns.resting(link)]
        if len(resting) == len(credentialled):
            return f"every key is in cooldown after a quota refusal ({', '.join(resting)})"
        return "no provider link could be tried"

    async def _ask(
        self,
        chat_model: Any,
        messages: list[dict[str, str]],
        schema: type[ModelT],
    ) -> tuple[ModelT, bool]:
        """One logical exchange: ask, and if the shape is wrong, ask again with the error.

        Returns the result and whether the second attempt was needed.

        A second failure is raised as :class:`UnusableOutput` rather than as the
        ``ValidationError`` itself. The model has now been shown the error and still cannot
        produce the shape, so this is the provider failing to answer, not our schema being
        wrong — and the chain is allowed to try one that can. The original error is kept as
        the cause, so nothing is lost from a traceback.
        """
        structured = chat_model.with_structured_output(schema)
        try:
            return self._validate(await structured.ainvoke(messages), schema), False
        except ValidationError as error:
            repair = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Your previous answer did not match the required schema and was "
                        f"rejected with this error:\n\n{error}\n\n"
                        "Return the same content again, corrected so that it validates. "
                        "Change only what the error requires."
                    ),
                },
            ]
            try:
                return self._validate(await structured.ainvoke(repair), schema), True
            except ValidationError as again:
                raise UnusableOutput(
                    f"the model did not return a valid {schema.__name__} even after being "
                    f"shown the validation error: {again}"
                ) from again

    @staticmethod
    def _validate(answer: Any, schema: type[ModelT]) -> ModelT:
        """Coerce whatever the integration returned into the schema.

        ``with_structured_output`` usually returns the model already, but some integrations
        hand back a dict, so both are accepted and anything else is a validation failure.
        """
        if isinstance(answer, schema):
            return answer
        if isinstance(answer, BaseModel):
            return schema.model_validate(answer.model_dump())
        return schema.model_validate(answer)

    async def _sleep_before_retry(self, attempt: int) -> None:
        """Exponential backoff with jitter, so retries do not arrive in lockstep."""
        delay = min(BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)), MAX_BACKOFF_SECONDS)
        await asyncio.sleep(delay * (0.5 + random.random() / 2))

    # ----------------------------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------------------------

    def manifest_models(self) -> dict[str, str]:
        """``provider (key n)/model`` per schema answered, for the run manifest."""
        return {record.schema_name: f"{record.label}/{record.model}" for record in self.records}

    def manifest_prompt_versions(self) -> dict[str, str]:
        """Prompt version per schema answered, for the run manifest."""
        return {record.schema_name: record.prompt_version for record in self.records}
