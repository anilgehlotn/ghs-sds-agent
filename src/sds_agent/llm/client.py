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
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from sds_agent.config import Settings
from sds_agent.llm.cache import ReplayMiss, ResponseCache, cache_key
from sds_agent.llm.providers import build_chat_model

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
        """Prepare the cache and the concurrency limit."""
        self.cache = ResponseCache(
            self.cache_dir if self.cache_dir is not None else self.settings.LLM_CACHE_DIR
        )
        self._gate = CallGate(self.settings.LLM_MAX_CONCURRENCY)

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

    def _primary(self) -> Any:
        """The primary chat model, built once."""
        if self.chat_model is None:
            self.chat_model = build_chat_model(self.provider, self.model, self.settings)
        return self.chat_model

    def _fallback(self) -> tuple[Any, str, str] | None:
        """The fallback chat model with its provider and model, when one is configured."""
        provider = self.settings.LLM_FALLBACK_PROVIDER
        if provider is None:
            return None
        model = self.settings.LLM_FALLBACK_MODEL
        if self.fallback_chat_model is None:
            self.fallback_chat_model = build_chat_model(provider, model, self.settings)
        return self.fallback_chat_model, provider, model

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
        """Try the primary provider, then the fallback, then give up."""
        attempts = 0
        last_error: BaseException | None = None

        targets: list[tuple[Any, str, str, bool]] = [
            (self._primary(), self.provider, self.model, False)
        ]
        fallback = self._fallback()
        if fallback is not None:
            targets.append((fallback[0], fallback[1], fallback[2], True))

        for chat_model, provider, model, is_fallback in targets:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                attempts += 1
                try:
                    result, repaired = await self._ask(chat_model, messages, schema)
                except ValidationError as error:
                    # The schema retry already happened inside _ask; a failure here means the
                    # model cannot produce this shape, which backing off will not fix.
                    raise LLMError(
                        f"{provider}/{model} did not return a valid {schema.__name__}: {error}"
                    ) from error
                except Exception as error:  # noqa: BLE001 - provider SDKs raise their own types
                    last_error = error
                    if not is_retryable(error) or attempt == MAX_ATTEMPTS:
                        break
                    await self._sleep_before_retry(attempt)
                    continue
                return result, LLMCallRecord(
                    provider=provider,
                    model=model,
                    prompt_version=prompt_version,
                    schema_name=schema.__name__,
                    cache_hit=False,
                    attempts=attempts,
                    fell_back=is_fallback,
                    repaired=repaired,
                )

        raise LLMError(
            f"{self.provider}/{self.model} failed after {attempts} attempt(s)"
            + (" including the fallback provider" if fallback is not None else "")
            + (f": {type(last_error).__name__}: {last_error}" if last_error else "")
        ) from last_error

    async def _ask(
        self,
        chat_model: Any,
        messages: list[dict[str, str]],
        schema: type[ModelT],
    ) -> tuple[ModelT, bool]:
        """One logical exchange: ask, and if the shape is wrong, ask again with the error.

        Returns the result and whether the second attempt was needed.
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
            return self._validate(await structured.ainvoke(repair), schema), True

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
        """``provider/model`` per schema answered, for the run manifest."""
        return {record.schema_name: f"{record.provider}/{record.model}" for record in self.records}

    def manifest_prompt_versions(self) -> dict[str, str]:
        """Prompt version per schema answered, for the run manifest."""
        return {record.schema_name: record.prompt_version for record in self.records}
