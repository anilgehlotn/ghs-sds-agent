"""The evaluation: every mixture through the whole system, against the frozen ground truth.

What is measured, and what is deliberately kept apart from it:

* **The classification is the result.** H-codes from the mixture's *classification*, not from
  its label — the label legitimately drops statements the classification holds (H318 beside
  H314, under the redundancy rule), so a label comparison would score a correct result as a
  miss.
* **The label and the P-statements are reported separately.** Several suppliers use older
  P-codes than the Rev. 11 dataset, so disagreement there is mostly edition drift and would
  only dilute the classification score.
* **Completeness is reported separately again.** A sheet whose every check passes can still be
  mostly stated absences; one number covering both would hide each behind the other.
* **Every mismatch carries a category**, read from ``eval/mismatch_categories.yaml`` and never
  guessed. The per-category table is the headline, not the recall figure: six codes no
  harmonised data could produce and six the engine got wrong are not the same result.

The runner needs no key and no network. Template mode is the default, the substance data comes
from the committed snapshot, and grounding is whatever the machine has — recorded in the
manifest either way, so a reader knows which it was.
"""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.evaluation.categories import (
    CATEGORIES_PATH,
    MismatchCatalog,
    load_categories,
)
from sds_agent.evaluation.ground_truth import GroundTruth, load_ground_truth, load_mixture
from sds_agent.models import (
    Component,
    MixtureInput,
    NotDetermined,
    PropertyValue,
    SafetyDataSheet,
)
from sds_agent.render import RenderedRun, from_state

MIXTURE_DIR = Path("eval/mixtures")
GROUND_TRUTH_DIR = Path("eval/ground_truth")
REPORT_DIR = Path("eval/reports")
RESULTS_JSON = "eval_results.json"
RESULTS_MD = "eval_results.md"

UNRECOGNISED_CASE_ID = "x1_hydrogen_chloride_name"
"""The extra case: m3 with the name the supplier's SDS uses.

Built in code and not added to ``eval/mixtures/``, because it is not an evaluation mixture —
it is the same mixture under a name the resolver does not know, and what it measures is
whether the system says so instead of quietly producing a document with no hazards. #44 fixed
that; this keeps it fixed.
"""

UNRECOGNISED_NAME = "hydrogen chloride"
"""The name on the Carl Roth SDS. The resolver knows the systematic ``chlorane``."""


# ------------------------------------------------------------------------------------------
# What one comparison produces
# ------------------------------------------------------------------------------------------


class CodeComparison(BaseModel):
    """One mixture's classification against its ground truth."""

    model_config = ConfigDict(extra="forbid")

    expected: list[str] = Field(default_factory=list)
    ours: list[str] = Field(default_factory=list)
    matched: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    extra: list[str] = Field(default_factory=list)

    @property
    def recall(self) -> float | None:
        """Matched over expected, or None when nothing was expected."""
        return len(self.matched) / len(self.expected) if self.expected else None

    @property
    def precision(self) -> float | None:
        """Matched over what we produced, or None when we produced nothing."""
        return len(self.matched) / len(self.ours) if self.ours else None


def compare_h_codes(expected: Sequence[str], ours: Sequence[str]) -> CodeComparison:
    """Compare two sets of H-codes, as sets and in a stable order.

    Sets, not lists: a code appearing twice in a classification — H314 from two rules, or
    H318 both implied and derived — is one claim about the mixture, and counting it twice
    would move the score without changing the sheet.
    """
    wanted, got = set(expected), set(ours)
    return CodeComparison(
        expected=sorted(wanted),
        ours=sorted(got),
        matched=sorted(wanted & got),
        missing=sorted(wanted - got),
        extra=sorted(got - wanted),
    )


class LabelComparison(BaseModel):
    """The signal word and pictograms, which are a label question, not a classification one."""

    model_config = ConfigDict(extra="forbid")

    expected_signal_word: str | None = None
    our_signal_word: str | None = None
    signal_word_matches: bool = False
    expected_pictograms: list[str] = Field(default_factory=list)
    our_pictograms: list[str] = Field(default_factory=list)
    pictograms_match: bool = False


class StatementComparison(BaseModel):
    """P-statements, reported and not scored.

    Kept out of the main result on purpose: the suppliers' sheets use several editions of
    Annex 3, so most disagreement here is edition drift rather than a selection error, and
    folding it into the classification score would make the score mean less.
    """

    model_config = ConfigDict(extra="forbid")

    expected: list[str] = Field(default_factory=list)
    ours: list[str] = Field(default_factory=list)
    matched: list[str] = Field(default_factory=list)
    only_expected: list[str] = Field(default_factory=list)
    only_ours: list[str] = Field(default_factory=list)


class VerificationSummary(BaseModel):
    """What the verification layers said about one run."""

    model_config = ConfigDict(extra="forbid")

    status: str
    deterministic_passed: bool
    failed_checks: list[str] = Field(default_factory=list)
    needs_review_sections: list[int] = Field(default_factory=list)
    blocking_audit_findings: int = 0
    advisory_audit_findings: int = 0
    issues_by_layer: dict[str, int] = Field(default_factory=dict)
    data_gaps: int = 0
    unidentified_components: list[str] = Field(default_factory=list)
    components_without_concentration: list[str] = Field(default_factory=list)
    components_without_hazard_data: list[str] = Field(default_factory=list)


class SectionCompleteness(BaseModel):
    """How much of one section carries a value."""

    model_config = ConfigDict(extra="forbid")

    section: int
    fields: int
    filled: int
    not_determined: int


class MixtureResult(BaseModel):
    """Everything measured about one mixture."""

    model_config = ConfigDict(extra="forbid")

    id: str
    product_name: str = ""
    classification: CodeComparison
    label: LabelComparison
    p_statements: StatementComparison
    verification: VerificationSummary
    completeness: list[SectionCompleteness] = Field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def fields_filled(self) -> int:
        """Fields carrying a value, across the sixteen sections."""
        return sum(section.filled for section in self.completeness)

    @property
    def fields_total(self) -> int:
        """Fields in the document, counting each list entry."""
        return sum(section.fields for section in self.completeness)


class ExtraCaseResult(BaseModel):
    """The unrecognised-component case: a pass/fail, not a score."""

    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    expectation: str
    status: str
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    unidentified_components: list[str] = Field(default_factory=list)
    h_codes: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0


class CategorisedMismatch(BaseModel):
    """One missing or extra code, with the explanation the committed file gives it."""

    model_config = ConfigDict(extra="forbid")

    mixture: str
    h_code: str
    direction: str
    category: str
    """``uncategorised`` when the file explains nothing about this mismatch."""

    reason: str = ""
    evidence: list[str] = Field(default_factory=list)
    reviewed: bool = False
    reviewed_by: str = ""
    reviewed_on: str = ""
    """Who signed this category off and when, carried through from the catalogue.

    The categories decide how the headline table reads, so the report says whose judgement it
    is rather than presenting it as a property of the measurement.
    """


class MismatchReport(BaseModel):
    """Every mismatch, categorised, plus the entries that no longer describe one."""

    model_config = ConfigDict(extra="forbid")

    mismatches: list[CategorisedMismatch] = Field(default_factory=list)
    stale_entries: list[dict[str, str]] = Field(default_factory=list)

    @property
    def by_category(self) -> dict[str, int]:
        """How many mismatches each category accounts for."""
        counts: dict[str, int] = {}
        for item in self.mismatches:
            counts[item.category] = counts.get(item.category, 0) + 1
        return dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))

    @property
    def uncategorised(self) -> list[CategorisedMismatch]:
        """The mismatches nothing explains. The number to drive to zero."""
        return [item for item in self.mismatches if item.category == "uncategorised"]

    @property
    def unreviewed(self) -> list[CategorisedMismatch]:
        """Categorised by a draft nobody has checked yet."""
        return [
            item
            for item in self.mismatches
            if item.category != "uncategorised" and not item.reviewed
        ]


class Totals(BaseModel):
    """The classification result over all mixtures."""

    model_config = ConfigDict(extra="forbid")

    mixtures: int = 0
    expected: int = 0
    ours: int = 0
    matched: int = 0
    missing: int = 0
    extra: int = 0

    @property
    def recall(self) -> float | None:
        """Matched over expected."""
        return self.matched / self.expected if self.expected else None

    @property
    def precision(self) -> float | None:
        """Matched over produced."""
        return self.matched / self.ours if self.ours else None


class EvalReport(BaseModel):
    """One evaluation run, start to finish."""

    model_config = ConfigDict(extra="forbid")

    created_at: dt.datetime
    manifest: dict[str, Any]
    results: list[MixtureResult] = Field(default_factory=list)
    totals: Totals = Field(default_factory=Totals)
    mismatches: MismatchReport = Field(default_factory=MismatchReport)
    extra_cases: list[ExtraCaseResult] = Field(default_factory=list)
    categories_path: str = str(CATEGORIES_PATH)
    elapsed_seconds: float = 0.0


# ------------------------------------------------------------------------------------------
# Measuring one run
# ------------------------------------------------------------------------------------------


def _leaves(name: str, value: Any) -> list[tuple[str, bool]]:
    """Every value inside one field, each with whether it states an absence.

    The same shapes ``render.document`` counts, so "40 fields not determined" in a sheet and
    in this report are the same 40. A list is its entries: Section 9's seventeen properties
    are seventeen answers, not one.
    """
    if isinstance(value, NotDetermined):
        return [(name, True)]
    if isinstance(value, PropertyValue):
        return [(name, bool(value.not_determined_reason))]
    if isinstance(value, list):
        return [
            leaf for index, item in enumerate(value) for leaf in _leaves(f"{name}[{index}]", item)
        ]
    if value is None:
        return [(name, True)]
    return [(name, False)]


def section_completeness(sds: SafetyDataSheet) -> list[SectionCompleteness]:
    """Per section, how many fields carry a value and how many state an absence."""
    found: list[SectionCompleteness] = []
    for number in range(1, 17):
        section = sds.section(number)
        leaves = [
            leaf
            for field_name in type(section).model_fields
            for leaf in _leaves(field_name, getattr(section, field_name))
        ]
        absent = sum(1 for _, is_absent in leaves if is_absent)
        found.append(
            SectionCompleteness(
                section=number,
                fields=len(leaves),
                filled=len(leaves) - absent,
                not_determined=absent,
            )
        )
    return found


def verification_summary(run: RenderedRun) -> VerificationSummary:
    """The L0 to L5 picture of one run, as the document carries it."""
    report = run.compliance
    by_layer: dict[str, int] = {}
    for issue in run.issues:
        by_layer[issue.layer] = by_layer.get(issue.layer, 0) + 1
    return VerificationSummary(
        status=report.status,
        deterministic_passed=report.deterministic_passed,
        failed_checks=list(report.failed_check_ids),
        needs_review_sections=sorted(report.needs_review_sections),
        blocking_audit_findings=len(report.blocking_audit_findings),
        advisory_audit_findings=len(report.advisory_audit_findings),
        issues_by_layer=dict(sorted(by_layer.items())),
        data_gaps=len(report.data_gaps),
        unidentified_components=list(report.unidentified_components),
        components_without_concentration=list(report.components_without_concentration),
        components_without_hazard_data=list(report.components_without_hazard_data),
    )


def compare_label(truth: GroundTruth, run: RenderedRun) -> LabelComparison:
    """The signal word and the pictograms, each a plain yes or no."""
    label = run.classification.label
    expected_pictograms = sorted(truth.expected.pictograms)
    our_pictograms = sorted(label.pictograms)
    return LabelComparison(
        expected_signal_word=truth.expected.signal_word,
        our_signal_word=label.signal_word,
        signal_word_matches=truth.expected.signal_word == label.signal_word,
        expected_pictograms=expected_pictograms,
        our_pictograms=our_pictograms,
        pictograms_match=expected_pictograms == our_pictograms,
    )


def compare_statements(truth: GroundTruth, run: RenderedRun) -> StatementComparison:
    """P-statements, compared and reported but not scored."""
    expected = {code.replace(" ", "") for code in truth.expected.p_statements}
    ours = {
        statement.code.replace(" ", "")
        for statement in run.classification.label.precautionary_statements
    }
    return StatementComparison(
        expected=sorted(expected),
        ours=sorted(ours),
        matched=sorted(expected & ours),
        only_expected=sorted(expected - ours),
        only_ours=sorted(ours - expected),
    )


def classification_codes(run: RenderedRun) -> list[str]:
    """The H-codes of the mixture's classification, which is what is being measured."""
    return sorted({hazard.h_code for hazard in run.classification.hazards})


# ------------------------------------------------------------------------------------------
# The run
# ------------------------------------------------------------------------------------------


def mixture_files(directory: Path | str = MIXTURE_DIR) -> list[Path]:
    """Every evaluation mixture, in a stable order."""
    return sorted(Path(directory).glob("*.yaml"))


def unrecognised_case(mixture_dir: Path | str = MIXTURE_DIR) -> MixtureInput:
    """m3, with the component named as the supplier's SDS names it.

    Built from the m3 file rather than from literals so the concentrations stay the evaluation
    set's, and built in code rather than committed as a seventh mixture: it is a test of the
    system's honesty about a name it does not know, not a mixture to be classified.
    """
    base = load_mixture(Path(mixture_dir) / "m3_hydrochloric_acid_10.yaml")
    components = [
        Component(
            iupac_name=(
                UNRECOGNISED_NAME if component.iupac_name == "chlorane" else component.iupac_name
            ),
            concentration_pct=component.concentration_pct,
            display_name=component.display_name,
        )
        for component in base.components
    ]
    return MixtureInput(components=components)


def _run_one(mixture: MixtureInput, name: str, runner: Any) -> tuple[RenderedRun, float]:
    """One mixture through the whole graph, with the wall clock it took."""
    import time

    started = time.monotonic()
    state = runner(mixture)
    elapsed = time.monotonic() - started
    return from_state(state, name), round(elapsed, 3)


def evaluate_mixture(
    path: Path, truth: GroundTruth, runner: Any
) -> tuple[MixtureResult, RenderedRun]:
    """Run one evaluation mixture and compare it with its frozen ground truth.

    Returns the finished run beside the comparison, because the report's manifest has to be
    the manifest of a document that was actually produced — and running a mixture twice to
    get one would double the evaluation's cost for no information.
    """
    run, elapsed = _run_one(load_mixture(path), path.stem, runner)
    result = MixtureResult(
        id=path.stem,
        product_name=truth.product_name,
        classification=compare_h_codes(
            [hazard.h_code for hazard in truth.expected.hazards], classification_codes(run)
        ),
        label=compare_label(truth, run),
        p_statements=compare_statements(truth, run),
        verification=verification_summary(run),
        completeness=section_completeness(run.sds),
        elapsed_seconds=elapsed,
    )
    return result, run


def evaluate_unrecognised_case(
    runner: Any, mixture_dir: Path | str = MIXTURE_DIR
) -> ExtraCaseResult:
    """The extra case, scored pass or fail on whether the system said what it did not know.

    A pass means three things at once: the status is ``needs_review``, the unknown name is in
    the reasons a reader sees, and the document does not claim the mixture is unclassified.
    """
    run, elapsed = _run_one(unrecognised_case(mixture_dir), UNRECOGNISED_CASE_ID, runner)
    report = run.compliance
    named = any(UNRECOGNISED_NAME in reason for reason in report.reasons)
    return ExtraCaseResult(
        id=UNRECOGNISED_CASE_ID,
        description=(
            f"m3 with its component named {UNRECOGNISED_NAME!r}, as the supplier SDS names it; "
            "the resolver knows only the systematic 'chlorane'"
        ),
        expectation=(
            f"needs_review, with {UNRECOGNISED_NAME!r} named in the reasons a reader sees"
        ),
        status=report.status,
        passed=report.status == "needs_review"
        and named
        and UNRECOGNISED_NAME in report.unidentified_components,
        reasons=list(report.reasons),
        unidentified_components=list(report.unidentified_components),
        h_codes=classification_codes(run),
        elapsed_seconds=elapsed,
    )


def categorise(results: Sequence[MixtureResult], catalog: MismatchCatalog) -> MismatchReport:
    """Attach the committed explanation to every mismatch, and report what does not line up."""
    mismatches: list[CategorisedMismatch] = []
    seen: set[tuple[str, str, str]] = set()
    for result in results:
        for direction, codes in (
            ("missing", result.classification.missing),
            ("extra", result.classification.extra),
        ):
            for h_code in codes:
                key = (result.id, h_code, direction)
                seen.add(key)
                entry = catalog.find(*key)
                mismatches.append(
                    CategorisedMismatch(
                        mixture=result.id,
                        h_code=h_code,
                        direction=direction,
                        category=entry.category if entry else "uncategorised",
                        reason=entry.reason if entry else "",
                        evidence=list(entry.evidence) if entry else [],
                        reviewed=bool(entry and entry.reviewed),
                        reviewed_by=(entry.reviewed_by or "") if entry else "",
                        reviewed_on=(
                            entry.reviewed_on.isoformat() if entry and entry.reviewed_on else ""
                        ),
                    )
                )
    stale = [
        {
            "mixture": entry.mixture,
            "h_code": entry.h_code,
            "direction": entry.direction,
            "category": entry.category,
        }
        for entry in catalog.entries
        if entry.key not in seen
    ]
    return MismatchReport(mismatches=mismatches, stale_entries=stale)


def totals_of(results: Sequence[MixtureResult]) -> Totals:
    """The classification result over every mixture."""
    return Totals(
        mixtures=len(results),
        expected=sum(len(result.classification.expected) for result in results),
        ours=sum(len(result.classification.ours) for result in results),
        matched=sum(len(result.classification.matched) for result in results),
        missing=sum(len(result.classification.missing) for result in results),
        extra=sum(len(result.classification.extra) for result in results),
    )


def eval_manifest(first: RenderedRun | None, settings: Any = None) -> dict[str, Any]:
    """What produced these numbers.

    Taken from a real run's manifest rather than rebuilt, so the mode, the grounding state and
    the data versions in this report are the ones the documents carry.
    """
    from sds_agent.config import Settings
    from sds_agent.render import ANNEX_VI_VERSION, GHS_VERSION, git_commit, git_dirty

    active = settings or Settings()
    manifest: dict[str, Any] = {
        "mode": first.mode if first is not None else "unknown",
        "models": dict(first.models) if first is not None else {},
        "grounding": first.grounding if first is not None else "unknown",
        "llm_provider": active.LLM_PROVIDER,
        "llm_model": active.LLM_MODEL or None,
        "llm_mode": active.LLM_MODE,
        "rule_pack": first.classification.rule_pack if first is not None else "unknown",
        "data_versions": {
            "annex_vi": ANNEX_VI_VERSION,
            "ghs": GHS_VERSION,
            "substance_snapshot_id": (
                first.sds.manifest.substance_snapshot_id if first is not None else "unknown"
            ),
            "git_commit": git_commit(),
            "git_dirty": git_dirty(),
        },
    }
    return manifest


def run_eval(
    *,
    mixture_dir: Path | str = MIXTURE_DIR,
    ground_truth_dir: Path | str = GROUND_TRUTH_DIR,
    categories_path: Path | str = CATEGORIES_PATH,
    runner: Any = None,
    settings: Any = None,
) -> EvalReport:
    """Run the whole evaluation and return the report.

    ``runner`` is injectable — it takes a ``MixtureInput`` and returns a finished graph state —
    so a test can drive the comparison and the report without running six documents, and the
    real thing is ``graph.final_state``.
    """
    import time

    from sds_agent.graph import final_state

    active_runner = runner or final_state
    catalog = load_categories(categories_path)
    started = time.monotonic()

    results: list[MixtureResult] = []
    first_run: RenderedRun | None = None
    for path in mixture_files(mixture_dir):
        truth = load_ground_truth(Path(ground_truth_dir) / path.name)
        result, run = evaluate_mixture(path, truth, active_runner)
        results.append(result)
        first_run = first_run or run

    extra = [evaluate_unrecognised_case(active_runner, mixture_dir)]
    elapsed = time.monotonic() - started

    return EvalReport(
        created_at=dt.datetime.now(dt.UTC),
        manifest=eval_manifest(first_run, settings),
        results=results,
        totals=totals_of(results),
        mismatches=categorise(results, catalog),
        extra_cases=extra,
        categories_path=str(categories_path),
        elapsed_seconds=round(elapsed, 2),
    )
