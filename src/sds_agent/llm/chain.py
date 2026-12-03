"""The provider chain: which credential to try next, and why the last one was left.

A public demo runs on free tiers, and a free tier's failure mode is a quota that resets
tomorrow. One key is therefore not a configuration, it is a single point of failure, so this
module turns the settings into an ordered list of **links** — one per provider *and key slot*
— ending in ``template``, which needs no credential and always works. A run therefore always
finishes; what changes is who wrote the prose, and that is reported rather than hidden.

Three rules decide everything here.

**A link is skipped before it is tried when its key is absent.** That is configuration, not
failure: a Space with one Gemini key should not spend an attempt discovering that the second
slot is empty. It is logged once, by name and slot, never by value.

**A link is left only for a reason that another link could fix** — a missing key, a 429 or
quota refusal, a 5xx, a timeout, a connection error. A schema or validation failure is ours:
the next provider would be asked the same malformed question and the bug would be hidden
behind a fallback. :func:`is_switchable` is the whole of that judgement and it is deliberately
narrower than the retry test, which also covers transient faults worth retrying *on the same
link*.

**A refused key is set aside, not retried.** A 429 means the quota is gone for a while, so the
link is put in cooldown for :data:`COOLDOWN_SECONDS` and the chain skips it until then rather
than paying a timeout on every call for the rest of the run. A key the provider refuses
*outright* — wrong, expired, unauthorised, or working from a region the provider does not
serve — is set aside permanently instead, because nothing about it will be different in sixty
seconds.

Nothing here makes a network call or holds a secret: a :class:`Link` carries the *name* of the
environment variable its key comes from, never the key.
"""

import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from sds_agent.config import PROVIDER_KEY_NAMES, Settings

TEMPLATE = "template"
"""The last link. It needs no key, makes no call and cannot fail."""

KEY_SLOTS = 2
"""How many key variables each provider may have: ``GEMINI_API_KEY`` and ``..._KEY_2``.

Two, because the point is to survive one key's daily quota, and a third slot would be more
configuration surface for the same property. :func:`key_var` names them.
"""

COOLDOWN_SECONDS = 60.0
"""How long a link is skipped after it refuses with a quota error."""

SWITCHABLE_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "quota",
    "resource_exhausted",
    "resource exhausted",
    "insufficient_quota",
    "500",
    "502",
    "503",
    "504",
    "overloaded",
    "unavailable",
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
)
"""Failures another credential could plausibly answer.

Matched on the message because each provider SDK raises its own exception types, and five
imports to catch five hierarchies would couple this module to all of them. The list is
deliberately about *transport and quota*: nothing here matches a validation or schema error,
and :func:`is_switchable` is what the client asks before it moves on.
"""

UNUSABLE_OUTPUT_MARKERS = (
    "tool_use_failed",
    "failed to parse tool call",
    "failed_generation",
    "invalid json",
    "unterminated string",
    "could not parse",
    "json_validate_failed",
)
"""A provider that answered, with something unusable.

Distinct from the transport failures above, and distinct again from a bug of ours. These say
the model produced a response and the response cannot be used: a tool call truncated
mid-JSON, arguments that will not parse. Groq's ``tool_use_failed`` is the one that prompted
this list — ``openai/gpt-oss-20b`` cut its answer off in the middle of a string on the
section schemas, which the next provider would very likely get right.

What makes it safe to route around, where a 400 "bad request" is not, is *where* the failure
is. A refused request says the question was wrong, and the next provider will be asked the
same question. Unusable output says the question was accepted and this particular model could
not answer it.
"""

CONFIG_ERROR_REASONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "location not supported by the provider",
        (
            "failed_precondition",
            "failed precondition",
            "user location is not supported",
            "location is not supported",
        ),
    ),
    (
        "the provider's API is not enabled for this key",
        (
            "accessnotconfigured",
            "api has not been used",
            "service_disabled",
            "api not enabled",
            "is not enabled",
        ),
    ),
    (
        "credential rejected by the provider",
        (
            "401",
            "403",
            "unauthorized",
            "unauthenticated",
            "permission_denied",
            "permission denied",
            "api key not valid",
            "api_key_invalid",
            "invalid api key",
            "invalid_api_key",
            "incorrect api key",
            "expired",
        ),
    ),
)
"""Failures that say *this credential cannot work here*, and the words for each.

These are the ones the chain was found not to handle. A demo deployed to Singapore met
``400 FAILED_PRECONDITION: User location is not supported for the API use.`` — a refusal with
no transport fault and no quota in it, so :func:`is_switchable` said no, the second key and
the template were never tried, and the run died with a provider message in it.

Two properties set them apart from everything above, and both matter.

**Another link can fix them.** A different key may be in a served project, or belong to a
vendor that serves this region, so the chain must move on rather than raise. That is the bug
the Singapore run exposed.

**They are permanent for that key on this server.** A quota resets; a region does not, and a
revoked key does not. So the link is set aside for the life of the process by
:meth:`Cooldowns.disable` instead of being put in a sixty-second cooldown that would have it
asked again, and refused again, on the next section.

Ordered, because one message can match two groups: a location refusal arrives as an HTTP 400
whose body also carries ``PERMISSION_DENIED`` on some paths, and "the region is not served"
is the more useful of the two things to tell an operator. The first match wins.
"""

QUOTA_MARKERS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
    "resource_exhausted",
    "resource exhausted",
    "insufficient_quota",
)
"""The subset that means "this credential is spent for now", which starts a cooldown."""


def config_error_reason(error: BaseException) -> str:
    """Why this credential cannot work here, in a few words — or ``""`` if it can.

    The words are ours, not the provider's: they are printed in a manifest, in a sheet and in
    a public UI, and a provider message can carry a request id, a project number or the
    request body. "location not supported by the provider" is the whole of what a reader
    needs.

    Truthy means *permanent for this link*, which is the decision the client makes from it:
    switch away, and never come back to this one.
    """
    text = f"{type(error).__name__} {error}".casefold()
    for reason, markers in CONFIG_ERROR_REASONS:
        if any(marker in text for marker in markers):
            return reason
    return ""


def is_config_error(error: BaseException) -> bool:
    """True when the provider refused the credential itself rather than the request."""
    return bool(config_error_reason(error))


def is_unusable_output(error: BaseException) -> bool:
    """True when the provider answered and the answer cannot be used.

    Recognised two ways. :class:`~sds_agent.llm.client.UnusableOutput` is raised by the
    client itself once a model's answer has failed validation *and* the repair retry has
    failed too — at that point the model has had two attempts at the shape and cannot make
    it. The markers catch the same thing reported by the provider instead of by us: a tool
    call truncated mid-JSON comes back as an HTTP 400, which would otherwise be read as a
    refused request and raised.
    """
    from sds_agent.llm.client import UnusableOutput

    if isinstance(error, UnusableOutput):
        return True
    text = f"{type(error).__name__} {error}".casefold()
    return any(marker in text for marker in UNUSABLE_OUTPUT_MARKERS)


def is_switchable(error: BaseException) -> bool:
    """True when another provider or key could answer where this one did not.

    Three things qualify: a credential the provider will not accept here, a transport or
    quota failure, and a model that answered with something unusable. What does **not**
    qualify is a failure of ours.

    A bare :class:`pydantic.ValidationError` reaching here is one of ours — something built a
    model wrongly, outside the provider call — so it is false. A validation failure *of a
    provider's answer* does not arrive as a ``ValidationError``: the client converts it to
    :class:`~sds_agent.llm.client.UnusableOutput` at the point of validation, precisely so
    that "the model cannot produce this shape" and "we constructed a model wrongly" stop
    being the same exception. Trying the next provider on the second of those would ask it
    the same malformed question and bury the bug behind a fallback.
    """
    from pydantic import ValidationError

    if isinstance(error, ValidationError):
        return False
    if is_config_error(error) or is_unusable_output(error):
        return True
    text = f"{type(error).__name__} {error}".casefold()
    return any(marker in text for marker in SWITCHABLE_MARKERS)


def is_quota(error: BaseException) -> bool:
    """True when the failure means this credential is exhausted rather than unlucky."""
    text = f"{type(error).__name__} {error}".casefold()
    return any(marker in text for marker in QUOTA_MARKERS)


def key_var(provider: str, slot: int) -> str:
    """The environment variable holding one provider's key for one slot.

    Slot 1 is the existing name, so every current deployment keeps working untouched; later
    slots take a numeric suffix.
    """
    base = PROVIDER_KEY_NAMES.get(provider, f"{provider.upper()}_API_KEY")
    return base if slot <= 1 else f"{base}_{slot}"


@dataclass(frozen=True)
class Link:
    """One provider and key slot to try, or the template that ends the chain."""

    provider: str
    slot: int = 0
    """Which key variable this link uses. ``0`` for a provider that needs none."""

    index: int = 0
    """Where this link sits in the chain, so two keyless links stay distinct.

    ``fake`` appearing twice — primary and fallback — is two different stand-in models in the
    tests, and a chat model cache keyed on the provider name alone would hand the second link
    the first one's model and quietly make the fallback untestable.
    """

    model: str = ""
    key: str | None = field(default=None, repr=False, compare=False)
    """The credential. Kept out of ``repr`` so no log line or traceback can print it."""

    @property
    def is_template(self) -> bool:
        """Whether this is the link that cannot fail."""
        return self.provider == TEMPLATE

    @property
    def key_var(self) -> str:
        """The name of the variable this link's key comes from — the name, never the value."""
        return key_var(self.provider, self.slot)

    @property
    def label(self) -> str:
        """How this link is named in a log line, a manifest and the UI.

        ``gemini (key 2)`` rather than ``gemini``: two keys for one provider are two
        different quotas, and a reader asking why a run fell back needs to know which was
        spent.
        """
        if self.is_template or self.slot <= 0:
            return self.provider
        return f"{self.provider} (key {self.slot})"


def configured_chain(settings: Settings) -> tuple[list[Link], list[str]]:
    """The links to try, in order, and a line per link that was skipped.

    Reads ``LLM_PROVIDER_CHAIN`` when it is set, and otherwise builds the same chain the
    older settings described — the primary provider, then ``LLM_FALLBACK_PROVIDER`` if there
    is one — so an existing ``.env`` keeps its exact behaviour and nothing has to be migrated.

    The skip lines name the variable that was empty and never its value; they are returned
    rather than logged here so the caller decides where they go.
    """
    from sds_agent.llm.providers import NO_KEY_PROVIDERS

    skipped: list[str] = []
    links: list[Link] = []
    for provider, model in requested_providers(settings):
        if provider in NO_KEY_PROVIDERS:
            # Needs no credential, so it has no slots and cannot be skipped for want of one.
            links.append(Link(provider=provider, slot=0, model=model, index=len(links)))
            continue
        for slot in range(1, KEY_SLOTS + 1):
            key = (getattr(settings, key_var(provider, slot), None) or "").strip() or None
            if key is None:
                skipped.append(f"{provider} key {slot}: not configured")
                continue
            links.append(Link(provider=provider, slot=slot, model=model, key=key, index=len(links)))
    links.append(Link(provider=TEMPLATE, index=len(links)))
    return links, skipped


def requested_providers(settings: Settings) -> list[tuple[str, str]]:
    """The providers to try and the model for each, from whichever setting describes them.

    ``LLM_PROVIDER_CHAIN`` wins when set. Each provider's model comes from
    ``LLM_MODEL_<PROVIDER>`` if that is set, and otherwise from ``LLM_MODEL``, so one chain
    can span providers whose model names have nothing in common while the common case stays
    a single ``LLM_MODEL``.

    A hosted provider named twice is a configuration mistake and is collapsed; a keyless one
    is not, because the primary and the fallback may be two different stand-in models.
    """
    chain = [
        name.strip() for name in (settings.LLM_PROVIDER_CHAIN or "").split(",") if name.strip()
    ]
    explicit = bool(chain)
    if not chain:
        chain = [settings.LLM_PROVIDER]
        if settings.LLM_FALLBACK_PROVIDER:
            chain.append(settings.LLM_FALLBACK_PROVIDER)
    requested: list[tuple[str, str]] = []
    seen: set[str] = set()
    for position, provider in enumerate(chain):
        if provider == TEMPLATE:
            continue
        if provider == "fake":
            # Keyless: each appearance is its own link, and its model follows the position.
            requested.append((provider, _keyless_model(position, explicit, settings)))
            continue
        if provider in seen:
            continue
        seen.add(provider)
        requested.append((provider, model_for(provider, settings)))
    return requested


def _keyless_model(position: int, explicit: bool, settings: Settings) -> str:
    """Which model id a keyless link carries.

    Only ``fake`` is keyless, and only the tests use it; the second position takes
    ``LLM_FALLBACK_MODEL`` so the fallback link is distinguishable from the primary one,
    which is what the fallback tests assert.
    """
    if not explicit and position == 1 and settings.LLM_FALLBACK_MODEL:
        return settings.LLM_FALLBACK_MODEL
    return settings.LLM_MODEL


def model_for(provider: str, settings: Settings) -> str:
    """The model id to use for one provider.

    ``LLM_MODEL`` still answers for the single-provider case that every existing run uses;
    ``LLM_MODEL_GROQ`` and friends exist because a chain crossing vendors cannot share one
    model name. The fallback provider keeps reading ``LLM_FALLBACK_MODEL`` when that is what
    names it, so the old two-provider configuration is unchanged.
    """
    specific = getattr(settings, f"LLM_MODEL_{provider.upper()}", "") or ""
    if specific.strip():
        return specific.strip()
    if provider == settings.LLM_FALLBACK_PROVIDER and settings.LLM_FALLBACK_MODEL:
        return settings.LLM_FALLBACK_MODEL
    return settings.LLM_MODEL


@dataclass
class Cooldowns:
    """Which links are unavailable, and for how long.

    Two kinds of unavailable, because a chain meets two kinds of refusal. A quota refusal is
    temporary, so the link *rests* for :data:`COOLDOWN_SECONDS` and is then asked again. A
    refusal of the credential itself — expired, unauthorised, or a region the provider does
    not serve — will read the same in sixty seconds as it does now, so the link is
    :meth:`disable`\\ d for the life of the process and never asked again.

    Shared by every call on one client and touched from the worker threads LangGraph runs
    agents on, so the clock reads and writes are taken under a lock. ``monotonic`` rather
    than wall-clock time: a cooldown must not be shortened or extended by the machine's
    clock being adjusted mid-run.
    """

    seconds: float = COOLDOWN_SECONDS
    _until: dict[tuple[str, int, int], float] = field(default_factory=dict, init=False)
    _disabled: dict[tuple[str, int, int], str] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @staticmethod
    def _id(link: Link) -> tuple[str, int, int]:
        """What identifies one link for cooldown purposes.

        The position is part of it, not decoration. A chain may hold the same provider and
        slot twice — two keyless links, which is how the tests stand in for two vendors — and
        keying on the pair alone put the second link to sleep the moment the first was
        refused, so a fallback that was configured was never reached.
        """
        return (link.provider, link.slot, link.index)

    def start(self, link: Link) -> None:
        """Set this link aside for the cooldown period."""
        with self._lock:
            self._until[self._id(link)] = time.monotonic() + self.seconds

    def resting(self, link: Link, now: float | None = None) -> bool:
        """Whether this link is still in cooldown."""
        with self._lock:
            until = self._until.get(self._id(link))
            return until is not None and (now if now is not None else time.monotonic()) < until

    def disable(self, link: Link, reason: str) -> bool:
        """Set this link aside for good, returning True only the first time.

        The return value is how the caller logs this once rather than once per section: a
        permanently refused key would otherwise print the same line for every call in every
        run for the life of the process.
        """
        with self._lock:
            key = self._id(link)
            if key in self._disabled:
                return False
            self._disabled[key] = reason
            return True

    def disabled(self, link: Link) -> str:
        """Why this link was set aside permanently, or ``""`` if it was not."""
        with self._lock:
            return self._disabled.get(self._id(link), "")

    def available(self, links: Sequence[Link]) -> Iterator[Link]:
        """The links worth trying now: every one not set aside, and always the template."""
        for link in links:
            if link.is_template or not (self.disabled(link) or self.resting(link)):
                yield link
