"""The three prose agents, and the fields they are not allowed to write.

Each agent does the same four things: build the briefing, retrieve what it may cite, get prose
(from the LLM or from the statements themselves), and then **overwrite** every field that must
not come from a model. The order matters — the deterministic fields are assigned after the
prose, from the rule engine and the data layer, so a model that returns an exposure limit or a
transport entry cannot have it reach the document even if the schema somehow carried it.

What is never LLM-written, and where it comes from instead:

===========================================  ==========================================
Section 8 ``control_parameters``             stated absence: no limit source configured
Section 9 ``properties``                     stated absence per property, from data gaps
Section 11 ``acute_toxicity_estimates``      the rule engine's own derivations
Section 14 (all)                             stated absence: out of scope
Section 15 ``regulations``                   the rule pack and data sources actually used
Section 16                                   assembled from the run
===========================================  ==========================================
"""

import asyncio
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from sds_agent.agents.context import MixtureContext, build_context
from sds_agent.agents.grounding import Grounding, GroundingChunk
from sds_agent.agents.outputs import (
    EmergencyResponseOutput,
    HandlingExposureOutput,
    ProseField,
    ToxEcoRegOutput,
)
from sds_agent.agents.template import TEMPLATE_BUILDERS
from sds_agent.agents.validation import CitationPolicy, feedback_block, validate_prose
from sds_agent.llm.client import LLMClient
from sds_agent.models import (
    AccidentalRelease,
    CitedText,
    Disposal,
    Ecological,
    ExposureControls,
    FireFighting,
    FirstAid,
    HandlingStorage,
    MixtureClassification,
    OtherInfo,
    PhysicalChemical,
    PropertyValue,
    Regulatory,
    StabilityReactivity,
    Toxicological,
    Transport,
    VerificationIssue,
    not_determined,
)
from sds_agent.models.sds import SectionValue

TEMPLATE_PROVIDER = "template"
"""Recorded as the writer when every credentialled link was spent."""

PROMPT_DIR = Path(__file__).parent / "prompts"
PROMPT_VERSION = "v1"
"""Bumped when a prompt file changes; recorded in the manifest and in the cache key."""

NO_EXPOSURE_LIMIT_SOURCE = (
    "Not determined — no occupational exposure limit data source is configured"
)
"""Section 8 limits need a published list this system does not yet carry.

Worded as a stated absence like every other one: L5 requires a field in Sections 8, 9 and 14
that carries no value to open with "Not determined", so a reader can tell a missing number
from a measured one without reading the sentence.
"""

TRANSPORT_OUT_OF_SCOPE = (
    "Not determined — transport classification under the UN Model Regulations is outside "
    "this system's scope and must be assigned separately"
)

SECTION_9_PROPERTIES = (
    "Physical state",
    "Colour",
    "Odour",
    "pH",
    "Melting point/freezing point",
    "Initial boiling point and boiling range",
    "Flash point",
    "Evaporation rate",
    "Flammability",
    "Vapour pressure",
    "Vapour density",
    "Relative density",
    "Solubility",
    "Partition coefficient: n-octanol/water",
    "Auto-ignition temperature",
    "Decomposition temperature",
    "Kinematic viscosity",
)
"""The properties UN GHS Annex 4 Section 9 asks for, in the order it lists them."""

NO_MIXTURE_TEST_DATA = (
    "Not determined — no measured value for the mixture; a test on the mixture as supplied "
    "is required"
)

DISCLAIMER = (
    "Generated from the components and concentrations supplied. The classification is "
    "deterministic and auditable; narrative sections are drafted from the cited provisions "
    "and must be reviewed before issue."
)


def run_async(coro: Any) -> Any:
    """Run a coroutine from a synchronous node, loop or no loop.

    Graph nodes are synchronous, but a streamed run reaches them from inside an event loop in
    some LangGraph execution paths, where ``asyncio.run`` refuses to start a second one. Doing
    the work on its own thread covers both cases without the nodes having to know which they
    are in.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def load_prompt(name: str, version: str = PROMPT_VERSION) -> str:
    """One versioned prompt file."""
    return (PROMPT_DIR / f"{name}.{version}.md").read_text(encoding="utf-8")


def prompt_files() -> dict[str, str]:
    """Every prompt file and its version, for reporting."""
    return {
        path.name.split(".")[0]: path.name.split(".")[1] for path in sorted(PROMPT_DIR.glob("*.md"))
    }


@dataclass
class ProseAgent:
    """Shared machinery for the three agents that write prose.

    ``client`` is None in template mode, which is the default: no key, no network, no model.
    """

    client: LLMClient | None = None
    grounding: Grounding = field(default_factory=Grounding)
    prompt_version: str = PROMPT_VERSION
    last_chunks: list[GroundingChunk] = field(default_factory=list)
    """The passages this agent was given on its latest run.

    Kept because "how much did the agent actually have to cite?" is otherwise unanswerable
    from the outside: an agent with no passages writes a document that looks the same as one
    with fifty, and the count is what the manifest's grounding line is about.
    """

    last_issues: list[VerificationIssue] = field(default_factory=list)
    """The issues this agent's own L1/L3 checks raised on its latest run.

    The graph's default verifier reads these, which is how a citation the agent could not
    verify becomes a retry rather than a line in a finished document.
    """

    name: ClassVar[str] = "prose_agent"
    owned_sections: ClassVar[tuple[int, ...]] = ()
    schema: ClassVar[type[Any]] = ProseField
    """Identity is per class, not per instance: an agent is what it owns."""

    # ----------------------------------------------------------------------------------
    # The run
    # ----------------------------------------------------------------------------------

    def run(self, state: Any, feedback: list[VerificationIssue] | None = None) -> dict[int, Any]:
        """Write this agent's sections."""
        self.last_issues = []
        context = build_context(state)
        chunks = self.grounding.for_sections(context.classification, self.owned_sections)
        self.last_chunks = list(chunks)
        output = self._prose(context, chunks, feedback)
        policy = CitationPolicy.build(chunks, context.classification)
        return self._assemble(output, policy, context)

    def _prose(
        self,
        context: MixtureContext,
        chunks: list[GroundingChunk],
        feedback: list[VerificationIssue] | None,
    ) -> Any:
        """The prose for this agent, from the LLM or — if no credential could answer — the
        statements the rule engine selected.

        ``AllProvidersExhausted`` is the one failure that does not end the run. It means
        every key in the chain was spent or unreachable, which on a free tier is a Tuesday,
        not a bug; the template link exists exactly so the document still completes. What it
        must not do is complete *quietly*, so the fallback is recorded as a call of its own
        and the manifest, the sheet and the UI all say the prose was templated and why.

        Every other error still propagates. A schema failure or a refused request is ours to
        fix, and a run that papered over it with templated prose would hide the bug behind
        output that looks the same.
        """
        from sds_agent.llm.client import AllProvidersExhausted, LLMCallRecord

        if self.client is None:
            return TEMPLATE_BUILDERS[self.name](context.classification)
        messages = self.build_messages(context, chunks, feedback)
        try:
            return run_async(
                self.client.structured(messages, self.schema, prompt_version=self.prompt_version)
            )
        except AllProvidersExhausted as exhausted:
            self.client.records.append(
                LLMCallRecord(
                    provider=TEMPLATE_PROVIDER,
                    model=TEMPLATE_PROVIDER,
                    prompt_version=self.prompt_version,
                    schema_name=self.schema.__name__,
                    cache_hit=False,
                    attempts=0,
                    fell_back=True,
                    fallback_reason=exhausted.reason,
                )
            )
            return TEMPLATE_BUILDERS[self.name](context.classification)

    def build_messages(
        self,
        context: MixtureContext,
        chunks: list[GroundingChunk],
        feedback: list[VerificationIssue] | None,
    ) -> list[dict[str, str]]:
        """The prompt: the rules, the task, the briefing, the citable passages, any feedback."""
        passages = (
            "\n\n".join(chunk.as_prompt_block() for chunk in chunks)
            or "No passages were retrieved. Cite precautionary or hazard statement codes only."
        )
        parts = [
            load_prompt(self.name, self.prompt_version),
            context.render(),
            f"## CITABLE CONTEXT PASSAGES\n{passages}",
        ]
        if feedback:
            parts.append(feedback_block(feedback))
        return [
            {"role": "system", "content": load_prompt("system", self.prompt_version)},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    def _cited(
        self,
        field_name: str,
        section: int,
        prose: ProseField,
        policy: CitationPolicy,
        classification: MixtureClassification,
    ) -> SectionValue:
        """Validate one prose field, keeping its issues for the verifier.

        Template prose is assembled from codes the rule engine selected, so it is recorded as
        coming from the rule engine; only a model's words are recorded as ``llm``.
        """
        value, issues = validate_prose(
            field_name,
            section,
            prose,
            policy,
            classification,
            source_type="llm" if self.client is not None else "rule_engine",
        )
        self.last_issues.extend(issues)
        return value

    def _assemble(
        self, output: Any, policy: CitationPolicy, context: MixtureContext
    ) -> dict[int, Any]:
        """Turn validated prose into this agent's section models."""
        raise NotImplementedError


class EmergencyResponseAgent(ProseAgent):
    """Sections 4 to 6: first aid, fire fighting and accidental release."""

    name: ClassVar[str] = "emergency_response"
    owned_sections: ClassVar[tuple[int, ...]] = (4, 5, 6)
    schema: ClassVar[type[Any]] = EmergencyResponseOutput

    def _assemble(
        self, output: EmergencyResponseOutput, policy: CitationPolicy, context: MixtureContext
    ) -> dict[int, Any]:
        """Sections 4 to 6, every field validated prose."""

        def cited(name: str, section: int) -> SectionValue:
            """One validated field."""
            return self._cited(name, section, getattr(output, name), policy, context.classification)

        return {
            4: FirstAid(
                inhalation=cited("inhalation", 4),
                skin_contact=cited("skin_contact", 4),
                eye_contact=cited("eye_contact", 4),
                ingestion=cited("ingestion", 4),
                symptoms_and_effects=cited("symptoms_and_effects", 4),
                immediate_medical_attention=cited("immediate_medical_attention", 4),
            ),
            5: FireFighting(
                suitable_media=cited("suitable_media", 5),
                unsuitable_media=cited("unsuitable_media", 5),
                specific_hazards=cited("specific_hazards", 5),
                protective_equipment=cited("protective_equipment", 5),
            ),
            6: AccidentalRelease(
                personal_precautions=cited("personal_precautions", 6),
                environmental_precautions=cited("environmental_precautions", 6),
                containment_and_cleanup=cited("containment_and_cleanup", 6),
            ),
        }


class HandlingExposureAgent(ProseAgent):
    """Sections 7 to 10. Section 9's values never come from a model."""

    name: ClassVar[str] = "handling_exposure"
    owned_sections: ClassVar[tuple[int, ...]] = (7, 8, 9, 10)
    schema: ClassVar[type[Any]] = HandlingExposureOutput

    def _assemble(
        self, output: HandlingExposureOutput, policy: CitationPolicy, context: MixtureContext
    ) -> dict[int, Any]:
        """Sections 7, 8 and 10 as prose; Section 9 and the exposure limits deterministically."""

        def cited(name: str, section: int) -> SectionValue:
            """One validated field."""
            return self._cited(name, section, getattr(output, name), policy, context.classification)

        return {
            7: HandlingStorage(
                safe_handling=cited("safe_handling", 7),
                storage_conditions=cited("storage_conditions", 7),
                incompatibilities=cited("incompatibilities", 7),
            ),
            8: ExposureControls(
                control_parameters=not_determined(NO_EXPOSURE_LIMIT_SOURCE),
                engineering_controls=cited("engineering_controls", 8),
                eye_protection=cited("eye_protection", 8),
                skin_protection=cited("skin_protection", 8),
                respiratory_protection=cited("respiratory_protection", 8),
            ),
            9: PhysicalChemical(properties=physical_properties(context)),
            10: StabilityReactivity(
                reactivity=cited("reactivity", 10),
                chemical_stability=cited("chemical_stability", 10),
                hazardous_reactions=cited("hazardous_reactions", 10),
                conditions_to_avoid=cited("conditions_to_avoid", 10),
                incompatible_materials=cited("incompatible_materials", 10),
                decomposition_products=cited("decomposition_products", 10),
            ),
        }


class ToxEcoRegAgent(ProseAgent):
    """Sections 11 to 16. Only 11 to 13 carry prose."""

    name: ClassVar[str] = "tox_eco_reg"
    owned_sections: ClassVar[tuple[int, ...]] = (11, 12, 13, 14, 15, 16)
    schema: ClassVar[type[Any]] = ToxEcoRegOutput

    def _assemble(
        self, output: ToxEcoRegOutput, policy: CitationPolicy, context: MixtureContext
    ) -> dict[int, Any]:
        """Sections 11 to 13 as prose; 14 to 16 deterministically."""

        def cited(name: str, section: int) -> SectionValue:
            """One validated field."""
            return self._cited(name, section, getattr(output, name), policy, context.classification)

        summaries = [
            value
            for index, prose in enumerate(output.toxicological_summaries)
            if isinstance(
                value := self._cited(
                    f"summaries[{index}]", 11, prose, policy, context.classification
                ),
                CitedText,
            )
        ]
        # Section 11 holds a list of cited summaries, so an entry that could not be verified
        # is left out rather than turned into a stated absence inside the list.

        return {
            11: Toxicological(
                summaries=summaries,
                acute_toxicity_estimates=acute_toxicity_estimates(context.classification),
            ),
            12: Ecological(
                ecotoxicity=cited("ecotoxicity", 12),
                persistence_degradability=cited("persistence_degradability", 12),
                bioaccumulation=cited("bioaccumulation", 12),
                mobility=cited("mobility", 12),
                other_effects=cited("other_effects", 12),
            ),
            13: Disposal(disposal_methods=cited("disposal_methods", 13)),
            14: Transport(
                un_number=not_determined(TRANSPORT_OUT_OF_SCOPE),
                proper_shipping_name=not_determined(TRANSPORT_OUT_OF_SCOPE),
                transport_hazard_class=not_determined(TRANSPORT_OUT_OF_SCOPE),
                packing_group=not_determined(TRANSPORT_OUT_OF_SCOPE),
                environmental_hazards=not_determined(TRANSPORT_OUT_OF_SCOPE),
            ),
            15: Regulatory(regulations=regulatory_basis(context.classification)),
            16: OtherInfo(
                revision_date=dt.date.today(),
                data_sources=data_sources(context),
                abbreviations=list(ABBREVIATIONS),
                disclaimer=DISCLAIMER,
            ),
        }


# ------------------------------------------------------------------------------------------
# The deterministic fields
# ------------------------------------------------------------------------------------------

ABBREVIATIONS = (
    "ATE: acute toxicity estimate",
    "CAS: Chemical Abstracts Service registry number",
    "GHS: Globally Harmonized System of Classification and Labelling of Chemicals",
    "H-code: hazard statement code",
    "P-code: precautionary statement code",
    "SCL: specific concentration limit",
)


def physical_properties(context: MixtureContext) -> list[PropertyValue]:
    """Section 9, one entry per property Annex 4 asks for.

    Every value is a stated absence: a mixture's physical properties are measured on the
    mixture as supplied, and nothing in this system measures anything. Where a data gap names
    the property, its reason is used, so the sheet says why that particular value is missing
    rather than repeating one sentence seventeen times.
    """
    reasons = {gap.field.casefold(): gap.impact for gap in context.classification.data_gaps}
    properties: list[PropertyValue] = []
    for name in SECTION_9_PROPERTIES:
        key = name.split("/")[0].split(":")[0].strip().casefold()
        reason = next(
            (impact for field_name, impact in reasons.items() if key in field_name),
            None,
        )
        properties.append(
            PropertyValue(
                name=name,
                not_determined_reason=(
                    f"Not determined — {reason}" if reason else NO_MIXTURE_TEST_DATA
                ),
            )
        )
    return properties


def acute_toxicity_estimates(classification: MixtureClassification) -> list[str]:
    """Section 11's numerical measures, from the rule engine's own derivations.

    The engine records how it computed each acute toxicity result; that computation is the
    numerical measure Annex 4 Section 11 asks for, so it is quoted rather than restated.
    """
    estimates: list[str] = []
    for hazard in classification.hazards:
        if not hazard.hazard_class.value.startswith("acute_toxicity"):
            continue
        route = hazard.hazard_class.value.removeprefix("acute_toxicity_")
        line = (
            f"{hazard.derivation.computation} — {hazard.hazard_class.value} "
            f"Category {hazard.category} ({hazard.h_code}), route: {route}"
        )
        if line not in estimates:
            estimates.append(line)
    return estimates


def regulatory_basis(classification: MixtureClassification) -> list[CitedText]:
    """Section 15, the basis this classification was made on.

    Stated rather than researched: the system knows exactly which rule pack and which sources
    it used, and that is the regulatory information it can honestly report.
    """
    return [
        CitedText(
            text=(
                f"Classified under the {classification.rule_pack} rule pack, implementing the "
                "UN Globally Harmonized System of Classification and Labelling of Chemicals, "
                "Revision 11 (2025)."
            ),
            citations=["UN GHS Rev.11"],
            source_type="rule_engine",
        ),
        CitedText(
            text=(
                "Harmonised classifications and specific concentration limits for components "
                "are taken from EU CLP Regulation (EC) No 1272/2008 Annex VI, as amended by "
                "ATP 23 (Commission Delegated Regulation (EU) 2025/1222)."
            ),
            citations=["EU CLP Annex VI, ATP 23"],
            source_type="clp_annex_vi",
        ),
        CitedText(
            text=(
                "No national or regional regulatory inventory has been checked for this "
                "mixture. Supply, use and transport requirements in the jurisdiction of "
                "placing on the market must be confirmed separately."
            ),
            citations=[],
            source_type="rule_engine",
        ),
    ]


def data_sources(context: MixtureContext) -> list[str]:
    """Section 16's data sources: the ones the resolved records actually name."""
    named: list[str] = ["UN GHS Rev.11 (Purple Book)"]
    for record in context.substances.values():
        for classification in record.classifications:
            label = classification.source.reference
            if label and label not in named:
                named.append(label)
    return named
