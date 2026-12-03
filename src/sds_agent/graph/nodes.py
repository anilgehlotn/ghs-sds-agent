"""The graph's nodes: validate, resolve, classify, write, verify, review, assemble.

Control flow lives in the graph, not in a model. The only decision a node makes about where
the run goes next is ``verify``'s, which records who should try again; the router reads that
and sends the run back to those agents alone, never the whole graph.
"""

import datetime as dt
import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from sds_agent.agents.base import SectionAgent
from sds_agent.data.snapshot import SNAPSHOT_PATH, load_snapshot
from sds_agent.graph.events import node_started, retrying, validation_failed
from sds_agent.graph.state import SDSState
from sds_agent.models import (
    SECTION_MODELS,
    ComplianceReport,
    DataGap,
    MixtureInput,
    RunManifest,
    SafetyDataSheet,
    SectionStatus,
    SubstanceRecord,
    VerificationIssue,
)
from sds_agent.rule_engine import build_mixture_classification, classify_hazards
from sds_agent.verification.compliance import RESTATED_CHECKS, final_compliance

MAX_RETRIES = 2
"""How many times one agent may be sent back. After this its sections need review."""

TEMPLATE_MODEL = "template"
"""What the manifest records when prose came from the GHS statements, with no model."""

UNCALLED_MODEL = "none"
"""An agent that has a client but never called it: deterministic sections only."""

SubstanceProvider = Callable[[MixtureInput], dict[str, SubstanceRecord]]
"""Resolves a mixture's components to substance records."""

Verifier = Callable[[SDSState], list[VerificationIssue]]
"""Checks a draft and reports what is wrong with it. Reports only; never edits."""


# ------------------------------------------------------------------------------------------
# Providers and verifier defaults
# ------------------------------------------------------------------------------------------


def snapshot_provider(path: Path | str = SNAPSHOT_PATH) -> SubstanceProvider:
    """Resolve components from the committed snapshot, so a run needs no network."""

    def provide(mixture: MixtureInput) -> dict[str, SubstanceRecord]:
        snapshot = load_snapshot(path)
        resolved: dict[str, SubstanceRecord] = {}
        for component in mixture.components:
            key = component.iupac_name.strip().casefold()
            record = snapshot.get(key)
            if record is not None:
                resolved[key] = record
        return resolved

    return provide


def live_provider(curated_path: Path | str | None = None) -> SubstanceProvider:
    """Resolve components through the live data service.

    Off the default path on purpose: it reaches PubChem, so only a caller that wants network
    access should ask for it.
    """

    def provide(mixture: MixtureInput) -> dict[str, SubstanceRecord]:
        from sds_agent.data.http import CachedHttpClient
        from sds_agent.data.service import CURATED_PATH, get_substance

        resolved: dict[str, SubstanceRecord] = {}
        with CachedHttpClient() as client:
            for component in mixture.components:
                record = get_substance(
                    component.iupac_name,
                    client,
                    curated_path=curated_path if curated_path is not None else CURATED_PATH,
                )
                resolved[component.iupac_name.strip().casefold()] = record
        return resolved

    return provide


def no_issues(state: SDSState) -> list[VerificationIssue]:
    """A verifier that reports nothing, for a run that should not be checked."""
    return []


def draft_sheet(state: SDSState) -> SafetyDataSheet | None:
    """The sections written so far, assembled so a whole-document check can read them.

    ``verify_sds`` and the auditor both work on a finished sheet, which is what lets #18 point
    them at a document they did not watch being built. Inside the graph there is no finished
    sheet yet, so one is assembled provisionally: the compliance report and manifest are
    placeholders, and neither check reads them.
    """
    if state.classification is None or set(SECTION_MODELS) - set(state.sections):
        return None
    return SafetyDataSheet(
        **{f"section_{number}": state.sections[number] for number in SECTION_MODELS},
        section_status={},
        compliance=ComplianceReport(passed=True, issues=[], summary="draft, not yet reviewed"),
        manifest=RunManifest(
            input_sha256=input_sha256(state.input),
            substance_snapshot_id="draft",
            rule_pack=state.classification.rule_pack,
            models={},
            prompt_versions={},
            created_at=dt.datetime.now(dt.UTC),
        ),
    )


def standard_verifier(agents: Sequence[SectionAgent], settings: Any = None) -> Verifier:
    """The default verifier: L0 to L3 over the draft, plus the agents' own findings.

    Both are needed, and they do not overlap. ``verify_sds`` reads the finished document and
    knows nothing about how it was written, so it can check that a citation resolves but not
    that the agent was ever given it. An agent checked its citations against the passages it
    actually retrieved, so it catches one that resolves to a real provision the agent never
    saw. Each finds what the other cannot.
    """
    from sds_agent.verification.verifier import VerificationSettings, verify_sds

    active = settings or VerificationSettings()
    collect_agent_issues = agent_checks(agents)

    def verify(state: SDSState) -> list[VerificationIssue]:
        """Every deterministic finding about the current draft."""
        issues = list(collect_agent_issues(state))
        sheet = draft_sheet(state)
        if sheet is not None and state.classification is not None:
            issues.extend(verify_sds(sheet, state.classification, state.input, settings=active))
        return issues

    return verify


def agent_checks(agents: Sequence[SectionAgent]) -> Verifier:
    """The default verifier: whatever the agents' own L1 and L3 checks found.

    An agent validates its prose as it builds its sections — every citation against the
    passages it was actually given, every H-code against the classification the rule engine
    assigned — and keeps what failed. Collecting it here is what turns an unverifiable citation
    into a retry with that citation quoted back, instead of a line in a finished document.

    The full L0 to L4 layers arrive in #12; this is the part the agents can check themselves.
    """

    def verify(state: SDSState) -> list[VerificationIssue]:
        """Collect each agent's own findings."""
        issues: list[VerificationIssue] = []
        for agent in agents:
            issues.extend(getattr(agent, "last_issues", []))
        return issues

    return verify


def snapshot_id(path: Path | str = SNAPSHOT_PATH) -> str:
    """An identifier for the substance data a run used.

    The snapshot records the date it was built; that plus a digest of the file pins exactly
    which data produced a document.
    """
    file_path = Path(path)
    if not file_path.exists():
        return "unavailable"
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]
    return f"{file_path.name}@{digest}"


def input_sha256(mixture: MixtureInput) -> str:
    """A digest of the input, stable across runs and independent of field order."""
    canonical = mixture.model_dump_json()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------------------------------


def validate_input(state: SDSState) -> dict[str, Any]:
    """Check the input can be classified at all.

    ``MixtureInput`` already enforces its own shape, so what is left is whether the mixture
    carries enough to run a rule against: every mixture rule works on concentrations, and with
    none given there is nothing to sum.
    """
    node_started("validate_input", "checking the mixture input")
    issues: list[VerificationIssue] = []
    if not any(component.concentration_pct is not None for component in state.input.components):
        message = (
            "no component has a concentration, so no mixture rule can be evaluated; "
            "the result will be a document with no classification"
        )
        issues.append(
            VerificationIssue(
                layer="L0",
                section=None,
                field="components",
                rule_id="L0.input.no_concentrations",
                message=message,
                severity="error",
            )
        )
        validation_failed("validate_input", message, components=len(state.input.components))
    return {"input_issues": issues}


def make_resolve_substances(provider: SubstanceProvider) -> Callable[[SDSState], dict[str, Any]]:
    """The resolve node, bound to one substance provider."""

    def resolve_substances(state: SDSState) -> dict[str, Any]:
        """Resolve every component to a substance record."""
        node_started("resolve_substances", "resolving components")
        return {"substances": provider(state.input)}

    return resolve_substances


def classify(state: SDSState) -> dict[str, Any]:
    """Run the rule engine and build the label. The only place a hazard is assigned."""
    node_started("classify", "classifying the mixture")
    result = classify_hazards(state.input.components, state.substances)
    classification, notes = build_mixture_classification(result)
    return {"classification": classification, "label_notes": notes}


def make_agent_node(agent: SectionAgent) -> Callable[[SDSState], dict[str, Any]]:
    """A node that runs one section agent over its own sections only."""

    def run_agent(state: SDSState) -> dict[str, Any]:
        """Write this agent's sections, with any feedback from its last attempt."""
        feedback = state.feedback.get(agent.name) or None
        attempt = state.retry_counts.get(agent.name, 0)
        node_started(
            agent.name,
            f"writing sections {', '.join(str(s) for s in agent.owned_sections)}",
            attempt=attempt,
            sections=list(agent.owned_sections),
        )
        written = agent.run(state, feedback)
        unexpected = sorted(set(written) - set(agent.owned_sections))
        if unexpected:
            raise ValueError(f"agent {agent.name!r} wrote sections it does not own: {unexpected}")
        return {"sections": dict(written)}

    return run_agent


def make_verify(
    verifier: Verifier, agents: Sequence[SectionAgent]
) -> Callable[[SDSState], dict[str, Any]]:
    """The verify node, bound to one verifier and the agents that own the sections."""
    owner_of = {section: agent.name for agent in agents for section in agent.owned_sections}

    def verify(state: SDSState) -> dict[str, Any]:
        """Check the draft, then decide which agents should try again.

        An agent is sent back only for a section it owns, and only while it has retries left.
        Issues are recomputed in full, so a problem fixed on a retry stops being reported.
        """
        node_started("verify", "checking the draft")
        issues = list(verifier(state))
        for one in issues:
            if one.severity == "error":
                validation_failed(
                    "verify",
                    one.message,
                    rule_id=one.rule_id,
                    section=one.section,
                    field=one.field,
                    layer=one.layer,
                )

        blocked: dict[str, list[VerificationIssue]] = {}
        for issue in issues:
            if issue.severity != "error" or issue.section is None:
                continue
            owner = owner_of.get(issue.section)
            if owner is None:
                continue
            blocked.setdefault(owner, []).append(issue)

        retries = dict(state.retry_counts)
        feedback: dict[str, list[VerificationIssue]] = {}
        pending: list[str] = []
        for agent_name, agent_issues in blocked.items():
            if retries.get(agent_name, 0) >= MAX_RETRIES:
                continue
            retries[agent_name] = retries.get(agent_name, 0) + 1
            feedback[agent_name] = agent_issues
            pending.append(agent_name)
            retrying(
                agent_name,
                retries[agent_name],
                f"{len(agent_issues)} issue(s) to fix in "
                f"section(s) {sorted({i.section for i in agent_issues if i.section})}",
                rule_ids=[issue.rule_id for issue in agent_issues],
            )

        return {
            "issues": issues,
            "retry_counts": retries,
            "feedback": feedback,
            "pending_retries": sorted(pending),
        }

    return verify


def route_after_verify(state: SDSState) -> list[str]:
    """Send the run back to the agents that must try again, or on to the auditor.

    Returning several names fans the retry out: each agent reruns on its own sections, and
    nothing else in the graph repeats.
    """
    return list(state.pending_retries) if state.pending_retries else ["auditor"]


def make_auditor(reviewer: Any) -> Callable[[SDSState], dict[str, Any]]:
    """The auditor node, bound to one reviewer."""

    def auditor(state: SDSState) -> dict[str, Any]:
        """L4: an independent read of the whole draft. Reports; never edits.

        Findings land in ``audit_findings``, which the retry router never reads, so an audit
        cannot send an agent back to try again. The supervisor decides what they are worth.
        """
        node_started("auditor", "reviewing the draft")
        sheet = draft_sheet(state)
        if sheet is None or state.classification is None:
            return {}
        findings = reviewer.review(sheet, state.classification)
        for finding in findings:
            if finding.severity == "error":
                validation_failed(
                    "auditor",
                    finding.message,
                    rule_id=finding.rule_id,
                    section=finding.section,
                    layer=finding.layer,
                )
        return {"audit_findings": list(findings)}

    return auditor


def make_supervisor_final(
    agents: Sequence[SectionAgent], reviewer: Any = None
) -> Callable[[SDSState], dict[str, Any]]:
    """The supervisor node, bound to the agents so it can attribute exhausted retries.

    ``reviewer`` is the optional L5 model review. It is None in template mode, which is the
    default, and even when present it can only add notes — ``final_compliance`` decides the
    verdict before it is consulted.
    """

    def supervisor_final(state: SDSState) -> dict[str, Any]:
        """L5: run the deterministic compliance checks and decide what needs a human.

        A section needs review when the agent that owns it ran out of retries with errors
        still outstanding. Everything else is marked ok, including a section the verifier never
        looked at — the stubs state their own absences, so an empty section is not a failure.
        """
        node_started("supervisor_final", "final compliance review")
        errors = state.error_issues
        exhausted = {
            agent.name for agent in agents if state.retry_counts.get(agent.name, 0) >= MAX_RETRIES
        }
        failing_sections = {issue.section for issue in errors if issue.section is not None}

        status: dict[int, SectionStatus] = {}
        for agent in agents:
            needs_review = agent.name in exhausted and bool(
                failing_sections & set(agent.owned_sections)
            )
            for section in agent.owned_sections:
                if needs_review and section in failing_sections:
                    status[section] = "needs_review"
                else:
                    status[section] = "ok"

        if state.classification is None:
            raise ValueError("cannot review: the mixture was never classified")

        # Everything the document will carry, assembled before the checks run so that the
        # carry-through check is made against the output itself and not against its own
        # arguments. If a finding is dropped here, L5 says so.
        all_issues = [*state.input_issues, *state.issues, *state.audit_findings]
        report = final_compliance(
            state.sections,
            state.classification,
            section_status=status,
            issues=[*state.input_issues, *state.issues],
            audit_findings=state.audit_findings,
            resolver_gaps=resolver_gaps(state.substances),
            substances=state.substances,
            output_issues=all_issues,
            reviewer=reviewer,
        )

        already_announced = {issue.rule_id for issue in (*state.input_issues, *state.issues)}
        for check in report.failed_checks:
            if check.id in RESTATED_CHECKS:
                continue
            # A mixture where *nothing* carries a concentration was already announced by
            # ``validate_input``; announcing it again here would say the same thing twice. The
            # partial case — some components have one, some do not — has no earlier event, and
            # is exactly what the L5 check exists for, so that one is still announced.
            if (
                check.id == "L5.components.all_concentrations_given"
                and "L0.input.no_concentrations" in already_announced
            ):
                continue
            validation_failed(
                "supervisor_final",
                check.detail,
                rule_id=check.id,
                layer="L5",
            )

        audit_errors = report.blocking_audit_findings
        summary = (
            f"L5 {report.status}: {len(report.failed_checks)} of {len(report.checks)} "
            "deterministic check(s) failed"
        )
        if errors:
            summary += (
                f"; {len(errors)} blocking issue(s) across {len(failing_sections) or 1} section(s)"
            )
        if state.audit_findings:
            summary += f"; auditor raised {len(state.audit_findings)} finding(s)" + (
                f", {len(audit_errors)} at error severity" if audit_errors else ""
            )
        if report.needs_review_sections:
            summary += f"; sections {sorted(report.needs_review_sections)} need review"

        # ``passed`` is the deterministic verdict and nothing else: it says the checks that
        # can be proved were all met. The auditor's weight is carried by ``report.status``,
        # which an advisory finding does not move and a blocking one does — an LLM that could
        # fail a document on its own say-so would be a check with nothing behind it.
        return {
            "section_status": status,
            "final_compliance": report,
            "compliance": ComplianceReport(
                passed=report.deterministic_passed,
                issues=all_issues,
                summary=summary,
            ),
        }

    return supervisor_final


def resolver_gaps(substances: Mapping[str, SubstanceRecord]) -> list[DataGap]:
    """Every data gap the substance resolver recorded, across all components.

    The rule engine keeps its own gaps in the classification; these are the data layer's, and
    nothing downstream carries them, so L5 collects them here and the renderers report them
    beside the engine's.
    """
    return [gap for record in substances.values() for gap in record.data_gaps]


def make_assemble(
    agents: Sequence[SectionAgent], snapshot_path: Path | str = SNAPSHOT_PATH
) -> Callable[[SDSState], dict[str, Any]]:
    """The assemble node, bound to the agents it records in the manifest."""

    def assemble(state: SDSState) -> dict[str, Any]:
        """Build the finished document, failing loudly if a section is missing."""
        node_started("assemble", "assembling the safety data sheet")
        missing = sorted(set(SECTION_MODELS) - set(state.sections))
        if missing:
            raise ValueError(f"cannot assemble: sections {missing} were never written")
        if state.classification is None:
            raise ValueError("cannot assemble: the mixture was never classified")

        manifest = RunManifest(
            input_sha256=input_sha256(state.input),
            substance_snapshot_id=snapshot_id(snapshot_path),
            rule_pack=state.classification.rule_pack,
            models=_models_used(agents),
            prompt_versions=_prompt_versions_used(agents),
            created_at=dt.datetime.now(dt.UTC),
        )
        compliance = state.compliance or ComplianceReport(
            passed=not state.error_issues, issues=[], summary="not reviewed"
        )
        sds = SafetyDataSheet(
            **{f"section_{number}": state.sections[number] for number in SECTION_MODELS},
            section_status=dict(state.section_status),
            compliance=compliance,
            manifest=manifest,
        )
        return {"manifest": manifest, "sds": sds, "grounding": grounding_used(agents)}

    return assemble


def grounding_used(agents: Sequence[SectionAgent]) -> str:
    """What grounded this run, read off the agents that did the writing.

    Recorded on every run, grounded or not. A sheet written with no Purple Book passages
    behind it reads exactly like one written with them — same sections, same statement
    citations — so the only honest place for the difference is the manifest.
    """
    from sds_agent.graph.builder import grounding_of

    return str(grounding_of(agents).describe())


def _models_used(agents: Sequence[SectionAgent]) -> dict[str, str]:
    """What actually wrote each agent's prose, read off the calls that were made.

    An agent with no LLM client records ``template``: the prose came from the precautionary
    statements the rule engine selected, which is a different provenance from a model writing
    it, and the manifest must not blur the two.
    """
    used: dict[str, str] = {}
    for agent in agents:
        client = getattr(agent, "client", None)
        records = getattr(client, "records", None) if client is not None else None
        if not records:
            used[agent.name] = TEMPLATE_MODEL if client is None else UNCALLED_MODEL
            continue
        latest = records[-1]
        # ``label`` carries the key slot as well as the provider: two keys for one vendor are
        # two quotas, and a reader asking why a run fell back needs to know which was spent.
        written = f"{latest.label}/{latest.model}"
        if latest.cache_hit:
            written += " (cached)"
        elif latest.fallback_reason:
            # The reason travels with the provenance rather than beside it, so a manifest
            # read on its own still says why this is not what was configured. It is built by
            # the client from error *types*, never from provider text, so it holds no key.
            written += f" (after {latest.fallback_reason})"
        used[agent.name] = written
    return used


def _prompt_versions_used(agents: Sequence[SectionAgent]) -> dict[str, str]:
    """The prompt version behind each agent's sections."""
    versions: dict[str, str] = {}
    for agent in agents:
        version = getattr(agent, "prompt_version", None)
        if version:
            versions[agent.name] = str(version)
    return versions
