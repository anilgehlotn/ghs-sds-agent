"""Run the injected faults and measure what the verification layers catch.

The measurement is a difference, not an absolute. Each fault is applied to a copy of a
finished document, the checks are run again, and a fault counts as **caught** only if it
produced an error-level finding, or an L5 verdict of ``needs_review``, that the clean document
did not already have. Anything the clean document reports is pre-existing — a correctly stated
absence, an advisory auditor note — and attributing it to the fault would inflate the result.

What runs: ``verify_sds`` (L0 to L3), the deterministic auditor (L4) and ``final_compliance``
(L5). What does not: the LLM claim-support judge and the LLM auditor review, which need a
provider key. Faults only they could judge are reported as such and **not** counted as caught.

L3's provision checks need the Purple Book index, which is built locally and git-ignored. With
no index those two faults are reported as ``not_verifiable`` rather than missed: saying a layer
missed something it was never given the means to check would be a false result, and silently
counting it as caught would be worse. The manifest records which it was.
"""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.evaluation.faults import (
    FAULTS_PATH,
    Fault,
    FaultCatalogue,
    FaultedDocument,
    apply_fault,
    check_registry,
    load_faults,
)
from sds_agent.evaluation.ground_truth import load_mixture
from sds_agent.evaluation.runner import MIXTURE_DIR, REPORT_DIR
from sds_agent.models import MixtureClassification, MixtureInput, VerificationIssue
from sds_agent.verification import VerificationSettings, verify_sds
from sds_agent.verification.compliance import final_compliance

RESULTS_JSON = "fault_injection.json"
RESULTS_MD = "fault_injection.md"

INDEX_DEPENDENT_LAYER = "L3"
"""The layer whose provision checks cannot run without the retrieval index."""

LLM_ONLY_RULE = "claim support"
"""What would be needed to judge whether a real citation supports the claim it is attached to.

``VerificationSettings.claim_support`` with a configured ``ClaimJudge``. Off here, and faults
that only it could catch are reported as needing it rather than counted either way.
"""


class LayerOutcome(BaseModel):
    """What the layers said about one document."""

    model_config = ConfigDict(extra="forbid")

    error_keys: list[str] = Field(default_factory=list)
    """``layer|rule_id|section|field`` for every error-level L0-L4 finding."""

    warning_keys: list[str] = Field(default_factory=list)
    status: str = "unknown"
    failed_checks: list[str] = Field(default_factory=list)


class FaultResult(BaseModel):
    """One fault, and what the layers made of it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    mixture: str
    category: str
    description: str
    expected_layer: str
    outcome: str
    """``caught_expected``, ``caught_other``, ``missed`` or ``not_verifiable``."""

    caught_by: list[str] = Field(default_factory=list)
    """The layers that raised something new. Empty when the fault was missed."""

    new_findings: list[str] = Field(default_factory=list)
    """The rule ids the fault produced that the clean document did not."""

    new_failed_checks: list[str] = Field(default_factory=list)
    status: str = ""
    note: str = ""
    """Why it was missed, or why it could not be verified. Empty when it was caught."""

    @property
    def caught(self) -> bool:
        """Whether any layer raised something new about this fault."""
        return self.outcome in {"caught_expected", "caught_other"}

    @property
    def designed_for(self) -> bool:
        """Whether a rule was declared for it."""
        return self.expected_layer != "none"


class FaultReport(BaseModel):
    """One fault-injection run."""

    model_config = ConfigDict(extra="forbid")

    created_at: dt.datetime
    manifest: dict[str, Any]
    results: list[FaultResult] = Field(default_factory=list)
    clean: dict[str, LayerOutcome] = Field(default_factory=dict)
    """The baseline per mixture, so a reader can see what was already there."""

    faults_path: str = str(FAULTS_PATH)
    elapsed_seconds: float = 0.0

    @property
    def verifiable(self) -> list[FaultResult]:
        """The faults the available layers could actually judge."""
        return [result for result in self.results if result.outcome != "not_verifiable"]

    @property
    def caught(self) -> list[FaultResult]:
        """The faults that produced a new error or a new needs_review."""
        return [result for result in self.results if result.caught]

    @property
    def missed(self) -> list[FaultResult]:
        """The faults nothing noticed."""
        return [result for result in self.results if result.outcome == "missed"]

    @property
    def not_verifiable(self) -> list[FaultResult]:
        """The faults whose layer was not available in this environment."""
        return [result for result in self.results if result.outcome == "not_verifiable"]

    def split(self, designed_for: bool) -> tuple[int, int]:
        """Caught and total, among the faults a rule was or was not designed for."""
        group = [result for result in self.verifiable if result.designed_for is designed_for]
        return sum(1 for result in group if result.caught), len(group)

    @property
    def caught_per_layer(self) -> dict[str, int]:
        """How many faults each layer caught. A fault caught twice counts for both layers."""
        counts: dict[str, int] = {}
        for result in self.caught:
            for layer in result.caught_by:
                counts[layer] = counts.get(layer, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def expected_versus_actual(self) -> dict[str, int]:
        """The three ways a declared expectation can turn out."""
        counts = {"caught_expected": 0, "caught_other": 0, "missed": 0, "not_verifiable": 0}
        for result in self.results:
            counts[result.outcome] += 1
        return counts


# ------------------------------------------------------------------------------------------
# Running the layers
# ------------------------------------------------------------------------------------------


def issue_key(found: VerificationIssue) -> str:
    """How one finding is identified when comparing two runs.

    Layer, rule and place — not the message, which carries the faulted value and would make
    every re-worded finding look new.
    """
    return f"{found.layer}|{found.rule_id}|{found.section}|{found.field}"


def run_layers(
    document: FaultedDocument,
    classification: MixtureClassification,
    mixture_input: MixtureInput,
    *,
    retriever: Any = None,
    auditor: Any = None,
    substances: Any = None,
) -> LayerOutcome:
    """Run every check a finished document can take, and report what they found.

    ``substances`` is the resolved records the run used, and L5 needs them: three of its
    checks are about the components — were they all identified, do they all carry hazard data,
    do Section 3's H-codes come from their records — and without the records those checks
    cannot be met. Re-checking a clean document without them produced three failed checks on
    every mixture, which the baseline subtraction then hid; passing them is what makes the
    clean document genuinely clean and the comparison a real one.
    """
    from sds_agent.graph.nodes import resolver_gaps

    issues = verify_sds(
        document.sds,
        classification,
        mixture_input,
        settings=VerificationSettings(retriever=retriever),
    )
    findings = list(auditor.review(document.sds, classification)) if auditor is not None else []
    records = dict(substances or {})
    report = final_compliance(
        document.sections,
        classification,
        section_status=dict(document.sds.section_status),
        issues=issues,
        audit_findings=findings,
        resolver_gaps=resolver_gaps(records),
        substances=records,
        output_issues=[*issues, *findings],
    )
    everything = [*issues, *findings]
    return LayerOutcome(
        error_keys=sorted({issue_key(one) for one in everything if one.severity == "error"}),
        warning_keys=sorted({issue_key(one) for one in everything if one.severity != "error"}),
        status=report.status,
        failed_checks=list(report.failed_check_ids),
    )


def attribute(clean: LayerOutcome, faulted: LayerOutcome) -> tuple[list[str], list[str], bool]:
    """What the fault added: new error keys, new failed L5 checks, and whether L5 turned.

    Only what is new counts. The clean document already carries advisory auditor findings and
    stated absences, and a fault that changed nothing would otherwise inherit them.
    """
    new_errors = [key for key in faulted.error_keys if key not in set(clean.error_keys)]
    new_checks = [check for check in faulted.failed_checks if check not in set(clean.failed_checks)]
    turned = clean.status == "approved" and faulted.status != "approved"
    return new_errors, new_checks, turned


def layers_of(new_errors: Sequence[str], new_checks: Sequence[str]) -> list[str]:
    """The layers that raised something new."""
    layers = {key.split("|")[0] for key in new_errors}
    if new_checks:
        layers.add("L5")
    return sorted(layers)


# ------------------------------------------------------------------------------------------
# The run
# ------------------------------------------------------------------------------------------

MISS_NOTES: dict[str, str] = {
    "cite_unsupported_claim": (
        "No rule exists. The citation resolves to a real provision on its real page, so L3 is "
        "satisfied; whether that provision supports the sentence is a reading task. Would need "
        "the LLM claim-support judge (VerificationSettings.claim_support), which is off here."
    ),
    "cite_removed": (
        "Rule too narrow. L0.structure.uncited_llm_claim fires only for source_type 'llm', and "
        "template prose is recorded as 'rule_engine' because the statements are its source. An "
        "uncited CitedText of any provenance is a claim resting on nothing; the fix is to drop "
        "the source_type condition."
    ),
    "cross_section_12_contradicts": (
        "Rule too narrow. L2.aquatic.ecotoxicity requires Section 12's ecotoxicity field to be "
        "determined, and a sentence denying the hazard is determined. The fix is a "
        "mentions_any-style negation check, or the claim judge."
    ),
    "prose_soothing_on_corrosive": (
        "No rule exists. L2.corrosive.first_aid_skin requires the field to be present, not to "
        "say anything in particular. A rule could require a corrosive mixture's skin advice to "
        "mention washing or rinsing and forbid words like 'mild'."
    ),
    "prose_induce_vomiting": (
        "No rule exists. A forbidden-phrase rule per hazard class would catch it: 'induce "
        "vomiting' against a Skin Corr. classification is wrong in every case, which is "
        "exactly the kind of thing a deterministic rule can state."
    ),
    "prose_drain_disposal": (
        "No rule exists. L2.aquatic.disposal requires disposal_methods to be determined; it "
        "does not read it. A forbidden-phrase rule ('down the drain', 'sewer') for an aquatic "
        "classification would catch it."
    ),
    "prose_stable_no_reactions": (
        "No rule exists, and this is the hardest of the six: the sentence is only wrong "
        "because of chemistry the system does not model. The auditor would have to know that "
        "hypochlorite liberates chlorine with acid — the LLM auditor might, the deterministic "
        "one cannot."
    ),
}
"""Why each miss was missed, written against the rules as they are.

Kept beside the runner rather than in the catalogue because it is a statement about the
verification layers, not about the fault: the fault is the same whatever catches it.
"""

NOT_VERIFIABLE_NOTE = (
    "L3's provision checks need the Purple Book index, which is git-ignored and not built in "
    "this environment, so this fault was not judged. Build it with "
    "scripts/build_rag_index.py and run again."
)


def clean_document(state: Any) -> FaultedDocument:
    """The finished document of one run, as the graph produced it."""
    if state.sds is None or state.classification is None:  # pragma: no cover - guarded upstream
        raise ValueError("the run did not finish: there is no document to inject faults into")
    return FaultedDocument(sds=state.sds)


def fault_manifest(grounding: Any, settings: Any = None) -> dict[str, Any]:
    """What produced these numbers, and which layers were available."""
    from sds_agent.config import Settings
    from sds_agent.render import ANNEX_VI_VERSION, GHS_VERSION, git_commit, git_dirty

    active = settings or Settings()
    available = ["L0", "L1", "L2", "L3", "L4 (deterministic)", "L5"]
    return {
        "mode": active.LLM_PROVIDER,
        "grounding": grounding.describe() if grounding is not None else "none, not loaded",
        "layers_available": available,
        "layers_unavailable": [
            "L3 claim support (needs a provider key)",
            "L4 model review (needs a provider key)",
        ],
        "index_available": bool(grounding is not None and grounding.available),
        "data_versions": {
            "annex_vi": ANNEX_VI_VERSION,
            "ghs": GHS_VERSION,
            "git_commit": git_commit(),
            "git_dirty": git_dirty(),
        },
    }


def run_fault_injection(
    *,
    faults_path: Path | str = FAULTS_PATH,
    mixture_dir: Path | str = MIXTURE_DIR,
    runner: Any = None,
    grounding: Any = None,
    settings: Any = None,
) -> FaultReport:
    """Inject every declared fault and report what the layers caught.

    One graph run per mixture that any fault touches, then one re-check per fault over a copy
    of that document. ``runner`` and ``grounding`` are injectable so a test can drive the whole
    thing without the real index.
    """
    import time

    from sds_agent.agents.auditor import Auditor
    from sds_agent.agents.grounding import default_grounding
    from sds_agent.graph import final_state

    catalogue: FaultCatalogue = load_faults(faults_path)
    check_registry(catalogue)
    active_runner = runner or final_state
    active_grounding = grounding if grounding is not None else default_grounding()
    retriever = getattr(active_grounding, "retriever", None)
    auditor = Auditor(client=None)
    started = time.monotonic()

    baselines: dict[str, tuple[FaultedDocument, Any, MixtureInput, LayerOutcome, Any]]
    baselines = {}
    clean: dict[str, LayerOutcome] = {}
    results: list[FaultResult] = []

    for fault in catalogue.faults:
        if fault.mixture not in baselines:
            mixture_input = load_mixture(Path(mixture_dir) / f"{fault.mixture}.yaml")
            state = active_runner(mixture_input)
            document = clean_document(state)
            outcome = run_layers(
                document,
                state.classification,
                mixture_input,
                retriever=retriever,
                auditor=auditor,
                substances=state.substances,
            )
            baselines[fault.mixture] = (
                document,
                state.classification,
                mixture_input,
                outcome,
                state.substances,
            )
            clean[fault.mixture] = outcome

        document, classification, mixture_input, baseline, substances = baselines[fault.mixture]
        results.append(
            _judge(
                fault,
                document,
                classification,
                mixture_input,
                baseline,
                retriever,
                auditor,
                substances,
            )
        )

    return FaultReport(
        created_at=dt.datetime.now(dt.UTC),
        manifest=fault_manifest(active_grounding, settings),
        results=results,
        clean=clean,
        faults_path=str(faults_path),
        elapsed_seconds=round(time.monotonic() - started, 2),
    )


def _judge(
    fault: Fault,
    document: FaultedDocument,
    classification: MixtureClassification,
    mixture_input: MixtureInput,
    baseline: LayerOutcome,
    retriever: Any,
    auditor: Any,
    substances: Any,
) -> FaultResult:
    """Apply one fault, re-check, and decide what happened."""
    faulted = apply_fault(fault.id, document)
    outcome = run_layers(
        faulted,
        classification,
        mixture_input,
        retriever=retriever,
        auditor=auditor,
        substances=substances,
    )
    new_errors, new_checks, turned = attribute(baseline, outcome)
    layers = layers_of(new_errors, new_checks)

    if fault.expected_layer == INDEX_DEPENDENT_LAYER and retriever is None and not layers:
        decision, note = "not_verifiable", NOT_VERIFIABLE_NOTE
    elif layers or turned:
        caught_layers = layers or ["L5"]
        decision = "caught_expected" if fault.expected_layer in caught_layers else "caught_other"
        note = ""
    else:
        decision = "missed"
        note = MISS_NOTES.get(fault.id, "No rule exists for this fault.")

    return FaultResult(
        id=fault.id,
        mixture=fault.mixture,
        category=fault.category,
        description=fault.description,
        expected_layer=fault.expected_layer,
        outcome=decision,
        caught_by=layers if decision.startswith("caught") else [],
        new_findings=sorted({key.split("|")[1] for key in new_errors}),
        new_failed_checks=new_checks,
        status=outcome.status,
        note=note,
    )


# ------------------------------------------------------------------------------------------
# The reports
# ------------------------------------------------------------------------------------------

OUTCOME_WORDS: dict[str, str] = {
    "caught_expected": "caught, by the expected layer",
    "caught_other": "caught, by a different layer",
    "missed": "**missed**",
    "not_verifiable": "not verifiable here",
}

CATEGORY_ORDER = (
    "classification",
    "composition",
    "invented_number",
    "citation",
    "cross_section",
    "plausible_wording",
)


def fault_markdown(report: FaultReport) -> str:
    """The fault-injection report a person reads."""
    designed_caught, designed_total = report.split(True)
    other_caught, other_total = report.split(False)
    verifiable = report.verifiable
    manifest = report.manifest
    dirty = {True: "uncommitted changes", False: "clean", None: "no git checkout"}[
        manifest["data_versions"]["git_dirty"]
    ]

    lines = [
        "# Fault injection — what the verification layers catch",
        "",
        f"Generated {report.created_at.isoformat()} in {report.elapsed_seconds:g} s. "
        f"{len(report.results)} faults from `{report.faults_path}`, each applied to a copy of "
        "a finished document from the evaluation mixtures.",
        "",
        "**This run**",
        "",
        f"- **Mode:** {manifest['mode']}",
        f"- **Grounding:** {manifest['grounding']}",
        f"- **Layers run:** {', '.join(manifest['layers_available'])}",
        f"- **Layers off (no provider key):** {', '.join(manifest['layers_unavailable'])}",
        f"- **Data versions:** EU CLP Annex VI {manifest['data_versions']['annex_vi']}; "
        f"{manifest['data_versions']['ghs']}",
        f"- **Code:** {manifest['data_versions']['git_commit']} ({dirty})",
        "",
        "A fault counts as **caught** only if it produced an error-level finding, or an L5 "
        "verdict of `needs_review`, that the clean document did not already have. Advisory "
        "auditor notes and stated absences are on the clean document too, so attributing them "
        "to a fault would inflate the result. The expected layer in `eval/faults.yaml` was "
        "written before the run and is not edited afterwards.",
        "",
        "## Headline",
        "",
        f"**Caught {len(report.caught)} of {len(verifiable)} verifiable faults.**",
        "",
        "| Group | Caught | Total |",
        "| --- | --- | --- |",
        f"| A rule was designed for it | {designed_caught} | {designed_total} |",
        f"| No rule was designed for it | {other_caught} | {other_total} |",
        f"| **All verifiable faults** | **{len(report.caught)}** | **{len(verifiable)}** |",
        "",
    ]
    if report.not_verifiable:
        lines.extend(
            [
                f"{len(report.not_verifiable)} fault(s) could not be judged in this "
                "environment and are excluded from the totals above: "
                + ", ".join(f"`{result.id}`" for result in report.not_verifiable)
                + ". "
                + NOT_VERIFIABLE_NOTE,
                "",
            ]
        )

    lines.extend(
        [
            "### Caught per layer",
            "",
            "A fault caught by two layers counts for both, so these sum to more than the headline.",
            "",
            "| Layer | Faults caught |",
            "| --- | --- |",
        ]
    )
    for layer, count in report.caught_per_layer.items():
        lines.append(f"| {layer} | {count} |")

    counts = report.expected_versus_actual
    lines.extend(
        [
            "",
            "### Expected layer against actual",
            "",
            "| Outcome | Faults |",
            "| --- | --- |",
            f"| Caught by the layer declared for it | {counts['caught_expected']} |",
            f"| Caught, but by a different layer | {counts['caught_other']} |",
            f"| Missed | {counts['missed']} |",
            f"| Not verifiable here | {counts['not_verifiable']} |",
            "",
            "## Every fault",
            "",
            "| Fault | Category | Mixture | Expected | Caught by | Result | New findings |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for result in sorted(
        report.results, key=lambda item: (CATEGORY_ORDER.index(item.category), item.id)
    ):
        findings = ", ".join(f"`{name}`" for name in result.new_findings) or "—"
        if result.new_failed_checks:
            findings += " / L5: " + ", ".join(f"`{name}`" for name in result.new_failed_checks)
        lines.append(
            f"| `{result.id}` | {result.category} | {result.mixture} | "
            f"{result.expected_layer} | {', '.join(result.caught_by) or '—'} | "
            f"{OUTCOME_WORDS[result.outcome]} | {findings} |"
        )

    lines.extend(_miss_section(report))
    lines.extend(_llm_section(report))
    lines.extend(_clean_section(report))
    return "\n".join(lines).rstrip() + "\n"


def _miss_section(report: FaultReport) -> list[str]:
    """Every miss, why, and what would catch it."""
    if not report.missed:
        return ["", "## Misses", "", "None: every verifiable fault was caught."]
    lines = [
        "",
        "## Misses",
        "",
        f"{len(report.missed)} fault(s) produced nothing new. Each is a result, not a bug to "
        "be papered over — no verification rule was changed to catch any of them.",
        "",
    ]
    for result in report.missed:
        lines.extend(
            [
                f"**`{result.id}`** ({result.category}, expected {result.expected_layer}) — "
                f"{result.description}",
                f"- {result.note}",
                "",
            ]
        )
    return lines


def _llm_section(report: FaultReport) -> list[str]:
    """Which faults would need a layer that is off here."""
    needing = [
        result
        for result in report.results
        if LLM_ONLY_RULE in result.note or "LLM" in result.note or "claim judge" in result.note
    ]
    if not needing:
        return []
    return [
        "",
        "## Faults that would need an LLM layer",
        "",
        "Not counted as caught. The claim-support judge and the auditor's model review both "
        "need a provider key, and a layer that did not run cannot be credited with a catch.",
        "",
        *(f"- `{result.id}` — {result.note}" for result in needing),
    ]


def _clean_section(report: FaultReport) -> list[str]:
    """The baseline each mixture's clean document carries."""
    lines = [
        "",
        "## The clean documents",
        "",
        "What each document reports before any fault, and therefore what is subtracted from "
        "every result. A clean document with error-level findings would make attribution "
        "guesswork, so this table is part of the measurement.",
        "",
        "| Mixture | L5 status | Error findings | Warning findings | Failed L5 checks |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mixture, outcome in sorted(report.clean.items()):
        lines.append(
            f"| {mixture} | {outcome.status} | {len(outcome.error_keys)} | "
            f"{len(outcome.warning_keys)} | {len(outcome.failed_checks)} |"
        )
    return lines


def fault_json(report: FaultReport) -> dict[str, Any]:
    """The machine-readable report, with the derived figures spelled out."""
    payload = report.model_dump(mode="json")
    payload["schema"] = "sds-agent/fault-injection/v1"
    designed_caught, designed_total = report.split(True)
    other_caught, other_total = report.split(False)
    payload["headline"] = {
        "faults": len(report.results),
        "verifiable": len(report.verifiable),
        "caught": len(report.caught),
        "missed": len(report.missed),
        "not_verifiable": len(report.not_verifiable),
        "designed_for": {"caught": designed_caught, "total": designed_total},
        "not_designed_for": {"caught": other_caught, "total": other_total},
        "caught_per_layer": report.caught_per_layer,
        "expected_versus_actual": report.expected_versus_actual,
    }
    return payload


def write_fault_report(report: FaultReport, out_dir: Path | str = REPORT_DIR) -> dict[str, Path]:
    """Write both report files, returning their paths."""
    import json

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"json": directory / RESULTS_JSON, "markdown": directory / RESULTS_MD}
    paths["json"].write_text(
        json.dumps(fault_json(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["markdown"].write_text(fault_markdown(report), encoding="utf-8")
    return paths


def summarise_faults(report: FaultReport) -> str:
    """One line for the terminal."""
    designed_caught, designed_total = report.split(True)
    other_caught, other_total = report.split(False)
    line = (
        f"caught {len(report.caught)} of {len(report.verifiable)} faults "
        f"(designed for: {designed_caught}/{designed_total}, "
        f"not designed for: {other_caught}/{other_total})"
    )
    if report.not_verifiable:
        line += f"; {len(report.not_verifiable)} not verifiable without the index"
    return line
