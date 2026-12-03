"""The shapes the API returns.

Every response is a Pydantic model, so the OpenAPI schema at ``/docs`` is the contract rather
than a description of one. Where a shape already exists — ``MixtureClassification``, the CLI's
JSON document — it is carried through rather than restated: two shapes for one fact is how a
UI ends up believing something the document denies.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.models import Component, MixtureClassification


class ProviderStatus(BaseModel):
    """One link of the provider chain, as the outside world may see it."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    """``gemini``, ``groq``, ``template`` — the vendor, not the credential."""

    slot: int = 0
    """Which key slot, 1-based. ``0`` for a link that needs no key."""

    key_var: str = ""
    """The *name* of the environment variable the key would come from. Never its value."""

    configured: bool = False
    """Whether that variable holds something. The only thing said about a key, ever."""


class HealthResponse(BaseModel):
    """What this server is, and whether it can take a run right now."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    version: str
    """The installed ``sds-agent`` version."""

    git_commit: str
    git_dirty: bool | None
    """Whether the working tree had uncommitted changes. None means there is no checkout."""

    mode: str
    """``template``, or ``provider/model`` when a model writes the prose."""

    grounding: str
    """The grounding state, in the same words the run manifest uses."""

    busy: bool
    """True while a full run holds the run gate; a new run would wait, not fail."""

    providers: list["ProviderStatus"] = Field(default_factory=list)
    """Each link of the provider chain, and whether its key is configured.

    Names and a yes/no, never a key or any part of one. A public demo has to be able to say
    "Gemini key 2 is not set" without that sentence being a credential leak, and a reader
    looking at a templated sheet has to be able to see why.
    """

    public_demo: bool = False
    """True on the hosted demo, which shows a notice about what does and does not run there."""


class MixtureSummary(BaseModel):
    """One evaluation mixture, as a UI needs it to offer a choice."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str | None = None
    components: list[Component]


class ClassifyResponse(BaseModel):
    """The rule engine's result for one mixture. No agents, no model, no retrieval.

    This is the endpoint #15's what-if slider calls on every move, so it carries the whole
    answer in one response — the hazards with their derivations and margins, the label, the
    data gaps and the components that counted for nothing — and nothing that would need a
    second request to interpret.
    """

    model_config = ConfigDict(extra="forbid")

    classification: MixtureClassification
    """The hazards, their derivations and the label, exactly as the engine produced them."""

    derivations: list[dict[str, Any]] = Field(default_factory=list)
    """The derivations flattened, each with ``margin_pct`` and the ``margin_unit`` it is in."""

    data_gaps: list[dict[str, Any]] = Field(default_factory=list)
    """Every gap, the engine's and the resolver's, each saying which one raised it."""

    unidentified_components: list[str] = Field(default_factory=list)
    components_without_concentration: list[str] = Field(default_factory=list)
    components_without_hazard_data: list[str] = Field(default_factory=list)
    """The three ways a component contributes nothing. Hazards shown are then incomplete."""

    elapsed_ms: float = 0.0
    """How long the classification took, for a caller deciding how often to call it."""


class SdsResponse(BaseModel):
    """One finished run: the document, the sheet and the verdict."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    name: str
    status: str
    """The L5 verdict, ``approved`` or ``needs_review``. The HTTP status is 200 either way."""

    document: dict[str, Any]
    """The JSON document, in the same shape the CLI writes."""

    markdown: str
    compliance: dict[str, Any]
    """The L0-L5 report, as the document carries it."""

    manifest: dict[str, Any]


class StoredRun(BaseModel):
    """A run fetched back from disk."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    document: dict[str, Any]
    markdown: str
    status: Literal["complete", "failed"] = "complete"
    """Whether this run produced a sheet at all.

    Not the L5 verdict — that lives in the document, where it belongs, and ``needs_review``
    is a *complete* run. This says only whether there is anything to read: ``failed`` means
    the run produced nothing, ``document`` is empty and ``reason`` says what is known.
    """

    reason: str = ""
    """Why a failed run produced nothing. Empty for every run that produced a sheet."""
