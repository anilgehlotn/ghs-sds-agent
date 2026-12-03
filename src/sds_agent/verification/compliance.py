"""L5: the supervisor's final compliance check.

Everything that decides the verdict is deterministic and runs on every document. The layer
exists because L0 to L4 each look at one aspect of the draft — its shape, its agreement with
the rule engine, its internal consistency, its citations — and none of them asks the question a
reviewer asks last: is this document fit to leave the building, and if not, exactly why.

Three properties are deliberate.

*The LLM cannot change the verdict.* An optional review runs only when a provider key is
configured, and it may add notes. It cannot turn a failed check into a passed one, cannot
turn ``needs_review`` into ``approved``, and never edits a section. A model that could sign
off its own colleagues' work would make every check above it decorative.

*Nothing is dropped.* Every auditor finding, every data gap from the resolver and from the
rule engine, and every section left needing review is carried into the report, and a check
proves it. A finding that vanishes between layers is worse than one that was never raised.

*A failure names itself.* Each check carries an id, a verdict and a detail that says what was
compared and what differed, so the report is readable without rerunning the system.
"""

import datetime as dt
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.models import (
    SECTION_MODELS,
    CitedText,
    DataGap,
    ExposureLimit,
    MixtureClassification,
    NotDetermined,
    PropertyValue,
    SafetyDataSheet,
    SectionStatus,
    SubstanceRecord,
    VerificationIssue,
)
from sds_agent.rule_engine import build_label
from sds_agent.verification.fields import section_fields

ComplianceStatus = Literal["approved", "needs_review"]
"""The only two verdicts. There is no third state where a document is partly signed off."""

DETERMINISTIC_LAYERS = ("L0", "L1", "L2", "L3")
"""The layers whose errors must be resolved before a document can be approved."""

NUMERIC_FIELDS: dict[int, frozenset[str] | None] = {
    8: frozenset({"control_parameters"}),
    9: frozenset({"properties"}),
    14: None,
}
"""The fields in Sections 8, 9 and 14 that carry data rather than advice.

Narrowed to the fields where a number would appear. Section 8 holds both kinds: its exposure
limits are data, while "wear eye protection" is advice chosen from the precautionary
statements, and demanding a source or a "Not determined" opening of the latter would report a
correctly stated absence as a compliance failure. ``None`` means every field of the section —
Section 14 is nothing but data entries.
"""

NUMERIC_SECTIONS = tuple(sorted(NUMERIC_FIELDS))
"""The sections where an unsourced number would do the most damage.

Exposure limits, the mixture's measured physical properties and the transport entry are the
three places a plausible-looking figure could be read straight off the sheet and acted on.
"""

NOT_DETERMINED_PREFIX = "Not determined \u2014"
"""How a stated absence must open, so a reader can tell one at a glance.

The model's ``NOT_DETERMINED_TEXT`` is the generic wording. A field that knows *why* it has no
value says so instead — "Not determined — transport classification ... is outside this
system's scope" — which is more use to a reviewer than the generic sentence, so the check
requires the opening and the em dash rather than the whole string.
"""

NUMBER_IN_TEXT_RE = re.compile(r"\d")
"""Any digit. A stated absence that contains one is not a stated absence.

"Not determined — 5 ppm" is the failure this guards against: an opening that tells a reader
there is no value, followed by a value, with no source behind it. Whichever half the reader
believes, the field is wrong, and a number in an SDS that nothing stands behind is the exact
failure this system exists to prevent. The wording and the number have to be separated by
hand, so the check refuses the field rather than guessing which was meant.
"""

RESTATED_CHECKS = frozenset(
    {
        "L5.verification.no_unresolved_failures",
        "L5.sections.none_need_review",
    }
)
"""Checks whose failure was already announced on the stream by an earlier layer.

Both report findings that ``validate_input`` or ``verify`` emitted as they happened, and the
retries behind a ``needs_review`` section were announced too. L5 still fails on them — they
are what keeps the document out of ``approved`` — but announcing them again would tell a
client watching the stream the same thing twice. Every other check is a finding that is new
at L5, and those are announced.
"""

TEMPLATE_REVIEW_NOTE = "llm_review: skipped (template mode)"
"""What the report records when no provider key is configured."""

CHECK_IDS = (
    "L5.sections.all_present",
    "L5.sections.annex_4_order",
    "L5.components.all_identified",
    "L5.components.all_concentrations_given",
    "L5.components.hazard_data_present",
    "L5.classification.matches_rule_engine",
    "L5.section_3.h_codes_from_substance_data",
    "L5.verification.no_unresolved_failures",
    "L5.sections.none_need_review",
    "L5.audit.findings_carried",
    "L5.numeric.values_sourced",
    "L5.numeric.absences_stated",
    "L5.data_gaps.all_present",
)
"""Every check, in the order the report lists them. Stable: a report is read by id."""


class ComplianceCheck(BaseModel):
    """One deterministic check and what it found."""

    model_config = ConfigDict(extra="forbid")

    id: str
    passed: bool
    detail: str


class FinalComplianceReport(BaseModel):
    """The supervisor's verdict, and everything it rests on."""

    model_config = ConfigDict(extra="forbid")

    status: ComplianceStatus
    checks: list[ComplianceCheck] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    """Why the document is not approved, one line each. Empty when it is."""

    needs_review_sections: dict[int, list[str]] = Field(default_factory=dict)
    """Section number to the reasons it needs a human, after retries were exhausted."""

    unidentified_components: list[str] = Field(default_factory=list)
    """Components the data layer could not identify, as they were supplied.

    Kept on the report rather than left in the reasons, because every output has to be able to
    name them: the banner a reader sees first, the terminal line, and the JSON.
    """

    components_without_concentration: list[str] = Field(default_factory=list)
    """Components supplied with no concentration, which no mixture rule can weigh."""

    components_without_hazard_data: list[str] = Field(default_factory=list)
    """Components identified but carrying no classification, and not documented as unhazardous.

    The three lists are the same failure wearing three faces: a component that counts for
    nothing in the classification. They are kept apart because the remedy differs — a name the
    resolver knows, a concentration, or a source — and a reader needs to know which.
    """

    audit_findings: list[VerificationIssue] = Field(default_factory=list)
    """Every L4 finding, blocking or not. Carried in full; a check proves none was dropped."""

    data_gaps: list[DataGap] = Field(default_factory=list)
    llm_review: str = TEMPLATE_REVIEW_NOTE
    llm_notes: list[str] = Field(default_factory=list)
    """Notes an optional model review added. Advisory only; they do not affect the status."""

    checked_at: dt.datetime | None = None

    @property
    def approved(self) -> bool:
        """Whether the document passed."""
        return self.status == "approved"

    @property
    def blocking_audit_findings(self) -> list[VerificationIssue]:
        """The auditor's findings that keep the document out of ``approved``.

        Severity is the auditor's own judgement, recorded on ``AuditFinding`` and carried onto
        the issue, so L5 reads it rather than inventing a weighting of its own. An auditor that
        says "error" is saying a reader of this sheet could be misled; a warning or a note is
        saying a reviewer should look, which is what the status already tells them.
        """
        return [finding for finding in self.audit_findings if finding.severity == "error"]

    @property
    def advisory_audit_findings(self) -> list[VerificationIssue]:
        """The auditor's findings that are reported and do not block."""
        return [finding for finding in self.audit_findings if finding.severity != "error"]

    @property
    def deterministic_passed(self) -> bool:
        """Whether every deterministic check passed, whatever the auditor said.

        This is what the document's own ``compliance.passed`` carries: the auditor's weight
        belongs to the status, and a sheet whose checks are all clean should not read as
        failing one.
        """
        return not self.failed_checks

    @property
    def failed_checks(self) -> list[ComplianceCheck]:
        """The checks that did not pass, in report order."""
        return [check for check in self.checks if not check.passed]

    @property
    def failed_check_ids(self) -> list[str]:
        """The ids of the checks that did not pass."""
        return [check.id for check in self.failed_checks]

    def check(self, check_id: str) -> ComplianceCheck:
        """One check by id."""
        for check in self.checks:
            if check.id == check_id:
                return check
        raise KeyError(f"no compliance check with id {check_id!r}")


def sections_of(sheet: SafetyDataSheet) -> dict[int, Any]:
    """A finished sheet's sections as a map, so one API covers a draft and a document."""
    return {number: sheet.section(number) for number in range(1, 17)}


def final_compliance(
    sections: Mapping[int, Any] | SafetyDataSheet,
    classification: MixtureClassification,
    *,
    section_status: Mapping[int, SectionStatus] | None = None,
    issues: Sequence[VerificationIssue] = (),
    audit_findings: Sequence[VerificationIssue] = (),
    resolver_gaps: Sequence[DataGap] = (),
    substances: Mapping[str, SubstanceRecord] | None = None,
    output_issues: Sequence[VerificationIssue] | None = None,
    reviewer: Any = None,
) -> FinalComplianceReport:
    """Run L5 over one document and return the verdict.

    ``sections`` is a map of section number to section model, or a finished sheet. A map is
    accepted because a missing section is a thing L5 has to be able to report, and a validated
    ``SafetyDataSheet`` cannot represent one.

    ``issues`` are the L0 to L3 findings, ``audit_findings`` the L4 ones. ``output_issues`` is
    the issue list that will actually be written to the document; when given, the carry-through
    check is made against it, which is what turns "nothing was dropped" into a real assertion
    about the output rather than about this function's own arguments.

    Reports only. Nothing here touches the document.
    """
    present = sections_of(sections) if isinstance(sections, SafetyDataSheet) else dict(sections)
    status_map = dict(section_status or {})
    gaps = _all_gaps(classification, resolver_gaps)
    carried = list(output_issues) if output_issues is not None else list(audit_findings)

    unidentified = unidentified_components(present, substances)
    no_concentration = components_without_concentration(present)
    no_hazard_data = components_without_hazard_data(present, substances)
    checks = [
        _check_all_present(present),
        _check_annex_4_order(present),
        _check_components_identified(present, substances, unidentified),
        _check_concentrations_given(present, no_concentration),
        _check_hazard_data_present(present, substances, no_hazard_data),
        _check_classification(present, classification),
        _check_section_3_h_codes(present, substances),
        _check_no_unresolved_failures(issues),
        _check_none_need_review(status_map, issues, audit_findings),
        _check_audit_findings_carried(audit_findings, carried),
        *_check_numeric(present),
        _check_data_gaps(gaps, classification, resolver_gaps),
    ]

    needs_review_sections = _needs_review_sections(status_map, issues, audit_findings)
    failed = [check for check in checks if not check.passed]
    reasons = [f"{check.id}: {check.detail}" for check in failed]
    blocking = [finding for finding in audit_findings if finding.severity == "error"]
    for finding in blocking:
        reasons.append(
            f"the auditor (L4) raised a blocking finding: {finding.rule_id} — {finding.message}"
        )

    report = FinalComplianceReport(
        status="needs_review" if failed or blocking else "approved",
        checks=checks,
        reasons=reasons,
        needs_review_sections=needs_review_sections,
        unidentified_components=unidentified,
        components_without_concentration=no_concentration,
        components_without_hazard_data=no_hazard_data,
        audit_findings=list(audit_findings),
        data_gaps=gaps,
        llm_review=TEMPLATE_REVIEW_NOTE,
        checked_at=dt.datetime.now(dt.UTC),
    )
    return _with_optional_review(report, present, classification, reviewer)


# ==========================================================================================
# The checks
# ==========================================================================================


def _check_all_present(sections: Mapping[int, Any]) -> ComplianceCheck:
    """All sixteen sections, and nothing that is not a section."""
    missing = sorted(set(SECTION_MODELS) - set(sections))
    unexpected = sorted(set(sections) - set(SECTION_MODELS))
    details = []
    if missing:
        details.append(f"sections {missing} are absent")
    if unexpected:
        details.append(f"{unexpected} are not GHS Annex 4 section numbers")
    return ComplianceCheck(
        id="L5.sections.all_present",
        passed=not details,
        detail="; ".join(details) or "all 16 sections are present",
    )


def _check_annex_4_order(sections: Mapping[int, Any]) -> ComplianceCheck:
    """Each number holds the section GHS Annex 4 assigns to it.

    Order in a document means each heading carries the content Annex 4 puts under it; the
    rendered Markdown is numbered 1 to 16 by construction. What can actually go wrong is a
    section landing in the wrong slot, which is what this compares.
    """
    wrong = [
        f"section {number} holds {type(sections[number]).__name__}, Annex 4 has "
        f"{SECTION_MODELS[number].__name__}"
        for number in sorted(set(sections) & set(SECTION_MODELS))
        if not isinstance(sections[number], SECTION_MODELS[number])
    ]
    return ComplianceCheck(
        id="L5.sections.annex_4_order",
        passed=not wrong,
        detail="; ".join(wrong) or "every section holds the content GHS Annex 4 assigns to it",
    )


def unidentified_components(
    sections: Mapping[int, Any], substances: Mapping[str, SubstanceRecord] | None
) -> list[str]:
    """The components the data layer could not identify, named as they were supplied.

    Read off Section 3 rather than off the input, so the check also works on a finished
    document that no run is attached to — which is what #18 needs. L0 already holds Section 3
    to exactly the supplied components, so the two cannot disagree without that failing first.
    """
    section_3 = sections.get(3)
    if section_3 is None or substances is None:
        return []
    lookup = {key.strip().casefold(): record for key, record in substances.items()}
    missing: list[str] = []
    for entry in section_3.components:
        record = lookup.get(entry.iupac_name.strip().casefold())
        if record is None or not record.resolved:
            missing.append(entry.iupac_name)
    return missing


def _check_components_identified(
    sections: Mapping[int, Any],
    substances: Mapping[str, SubstanceRecord] | None,
    unidentified: Sequence[str],
) -> ComplianceCheck:
    """Every supplied component must have been identified by the data layer.

    This is the check that stops the worst failure this system can produce. A component the
    resolver does not know contributes nothing to any rule, so a mixture of 11.5 % hydrogen
    chloride and water comes out with no hazards, no signal word and no pictogram — a document
    that looks like a clean bill of health for a corrosive acid. The rule engine records a data
    gap, but a gap is a note in an appendix; nothing before this check read it, and the
    document was approved.

    It is a deterministic failure rather than a warning because the output is not merely
    incomplete, it is wrong in the direction that matters: the absence of a hazard reads as the
    absence of danger.
    """
    section_3 = sections.get(3)
    if section_3 is None:
        return ComplianceCheck(
            id="L5.components.all_identified",
            passed=False,
            detail="section 3 is absent, so the components could not be checked",
        )
    if substances is None:
        return ComplianceCheck(
            id="L5.components.all_identified",
            passed=False,
            detail=(
                "could not be checked: the resolved substance records were not supplied, so "
                "there is no way to tell an identified component from an unidentified one. A "
                "check that did not run is not a check that passed"
            ),
        )
    if not unidentified:
        return ComplianceCheck(
            id="L5.components.all_identified",
            passed=True,
            detail=(
                f"all {len(section_3.components)} component(s) were identified and carry "
                "substance data"
            ),
        )
    named = ", ".join(repr(name) for name in unidentified)
    return ComplianceCheck(
        id="L5.components.all_identified",
        passed=False,
        detail=(
            f"{len(unidentified)} of {len(section_3.components)} component(s) could not be "
            f"identified: {named}. Each contributes nothing to any classification rule, so "
            "the mixture may be under-classified and the absence of a hazard here means no "
            "data rather than no danger. Supply the component's CAS number instead of its "
            "name, or the IUPAC name the resolver knows, or add it to the curated data file "
            "with its sources"
        ),
    )


def components_without_concentration(sections: Mapping[int, Any]) -> list[str]:
    """The components supplied with no concentration, named as they were supplied."""
    section_3 = sections.get(3)
    if section_3 is None:
        return []
    return [entry.iupac_name for entry in section_3.components if entry.concentration_pct is None]


def components_without_hazard_data(
    sections: Mapping[int, Any],
    substances: Mapping[str, SubstanceRecord] | None,
    known_not_classified_path: Path | str | None = None,
) -> list[str]:
    """Identified components carrying no classification that no source says is correct.

    A component already reported as unidentified is left out: it has no classification because
    it has no record, which the identification check reports with the remedy that fits.
    """
    from sds_agent.data.known_not_classified import KNOWN_NOT_CLASSIFIED_PATH, entry_for

    section_3 = sections.get(3)
    if section_3 is None or substances is None:
        return []
    path = known_not_classified_path or KNOWN_NOT_CLASSIFIED_PATH
    lookup = {key.strip().casefold(): record for key, record in substances.items()}

    found: list[str] = []
    for entry in section_3.components:
        record = lookup.get(entry.iupac_name.strip().casefold())
        if record is None or not record.resolved or record.classifications:
            continue
        if entry_for(record, path) is None:
            found.append(entry.iupac_name)
    return found


def _check_concentrations_given(
    sections: Mapping[int, Any], missing: Sequence[str]
) -> ComplianceCheck:
    """Every component must carry a concentration.

    The same failure as an unidentified component, reached a different way: every mixture rule
    works on concentrations, so a component without one is excluded from all of them. Supply
    hydrochloric acid with no concentration and the sheet comes back with no hazards at all.

    ``L0.input.no_concentrations`` already blocks a mixture where *nothing* has a
    concentration. This is the partial case, which was passing.
    """
    section_3 = sections.get(3)
    if section_3 is None:
        return ComplianceCheck(
            id="L5.components.all_concentrations_given",
            passed=False,
            detail="section 3 is absent, so the concentrations could not be checked",
        )
    if not missing:
        return ComplianceCheck(
            id="L5.components.all_concentrations_given",
            passed=True,
            detail=f"all {len(section_3.components)} component(s) carry a concentration",
        )
    named = ", ".join(repr(name) for name in missing)
    return ComplianceCheck(
        id="L5.components.all_concentrations_given",
        passed=False,
        detail=(
            f"{len(missing)} of {len(section_3.components)} component(s) were supplied with no "
            f"concentration: {named}. Every mixture rule works on concentrations, so each of "
            "these was excluded from all of them and the mixture may be under-classified. "
            "Supply the concentration in % w/w"
        ),
    )


def _check_hazard_data_present(
    sections: Mapping[int, Any],
    substances: Mapping[str, SubstanceRecord] | None,
    without_data: Sequence[str],
) -> ComplianceCheck:
    """An identified component must carry a classification, or a source saying it has none.

    An empty classification list means one of two things and the record cannot say which: the
    substance has no hazards, or no source reachable by this project has its data. The first is
    water; the second is a silent under-classification. So the empty list fails, and
    ``data/curated/known_not_classified.yaml`` is the only way to say it is correct — each
    entry quoting a source that states the substance does not meet GHS hazard criteria.
    """
    section_3 = sections.get(3)
    if section_3 is None:
        return ComplianceCheck(
            id="L5.components.hazard_data_present",
            passed=False,
            detail="section 3 is absent, so the components' hazard data could not be checked",
        )
    if substances is None:
        return ComplianceCheck(
            id="L5.components.hazard_data_present",
            passed=False,
            detail=(
                "could not be checked: the resolved substance records were not supplied. A "
                "check that did not run is not a check that passed"
            ),
        )
    if not without_data:
        return ComplianceCheck(
            id="L5.components.hazard_data_present",
            passed=True,
            detail=(
                "every identified component carries a classification, or a source stating it "
                "does not meet GHS hazard criteria"
            ),
        )
    named = ", ".join(repr(name) for name in without_data)
    return ComplianceCheck(
        id="L5.components.hazard_data_present",
        passed=False,
        detail=(
            f"no hazard classification found for: {named}. Each was identified but carries no "
            "classification from any source, so it contributed nothing to the classification "
            "and the mixture may be under-classified — an empty classification cannot be told "
            "apart from a substance that genuinely has no hazards. Add the substance's Annex "
            "VI row to data/curated/substances.yaml, or, if a source states it does not meet "
            "GHS hazard criteria, add it to data/curated/known_not_classified.yaml quoting "
            "that source"
        ),
    )


def _check_classification(
    sections: Mapping[int, Any], classification: MixtureClassification
) -> ComplianceCheck:
    """Section 2 must be the rule engine's output, element for element.

    The hazards are compared against the engine's own list and the label against what the
    label builder produces from that list, so a document whose hazards and label were tampered
    with consistently still fails.
    """
    section_2 = sections.get(2)
    if section_2 is None:
        return ComplianceCheck(
            id="L5.classification.matches_rule_engine",
            passed=False,
            detail="section 2 is absent, so the classification could not be compared",
        )

    carried = section_2.classification
    expected_label, _notes = build_label(list(classification.hazards))
    differences: list[str] = []

    if [h.model_dump() for h in carried.hazards] != [
        h.model_dump() for h in classification.hazards
    ]:
        differences.append(
            "hazards differ: "
            f"document {sorted(h.h_code for h in carried.hazards)}, "
            f"rule engine {sorted(h.h_code for h in classification.hazards)}"
        )
    if carried.rule_pack != classification.rule_pack:
        differences.append(
            f"rule pack differs: document {carried.rule_pack!r}, "
            f"rule engine {classification.rule_pack!r}"
        )

    differences.extend(
        _statement_difference(
            "H", carried.label.hazard_statements, expected_label.hazard_statements
        )
    )
    differences.extend(
        _statement_difference(
            "P", carried.label.precautionary_statements, expected_label.precautionary_statements
        )
    )
    if sorted(carried.label.pictograms) != sorted(expected_label.pictograms):
        differences.append(
            f"pictograms differ: document {sorted(carried.label.pictograms)}, "
            f"label builder {sorted(expected_label.pictograms)}"
        )
    if carried.label.signal_word != expected_label.signal_word:
        differences.append(
            f"signal word differs: document {carried.label.signal_word!r}, "
            f"label builder {expected_label.signal_word!r}"
        )

    return ComplianceCheck(
        id="L5.classification.matches_rule_engine",
        passed=not differences,
        detail="; ".join(differences)
        or (
            f"{len(classification.hazards)} hazard(s), "
            f"{len(expected_label.hazard_statements)} H-code(s), "
            f"{len(expected_label.precautionary_statements)} P-code(s), "
            f"{len(expected_label.pictograms)} pictogram(s) and the signal word are exactly the "
            "rule engine's"
        ),
    )


def _statement_difference(kind: str, carried: Sequence[Any], expected: Sequence[Any]) -> list[str]:
    """What differs between two statement lists: codes first, then wording."""
    carried_codes = sorted(statement.code for statement in carried)
    expected_codes = sorted(statement.code for statement in expected)
    if carried_codes != expected_codes:
        added = sorted(set(carried_codes) - set(expected_codes))
        removed = sorted(set(expected_codes) - set(carried_codes))
        parts = []
        if added:
            parts.append(f"added {added}")
        if removed:
            parts.append(f"removed {removed}")
        return [f"{kind}-codes differ from the rule engine: {', '.join(parts)}"]

    expected_text = {statement.code: statement.text for statement in expected}
    return [
        f"{statement.code} wording differs from the published statement: {statement.text[:60]!r}"
        for statement in carried
        if statement.text != expected_text[statement.code]
    ]


def _check_section_3_h_codes(
    sections: Mapping[int, Any], substances: Mapping[str, SubstanceRecord] | None
) -> ComplianceCheck:
    """Section 3's per-component H-codes must be the ones the data layer resolved.

    Section 3 reports each component's own classification, which is not the mixture's: a
    component can carry a code the mixture does not (H290 on hypochlorite, which needs a test
    the mixture has not had). So the authority here is the substance record, not the rule
    engine's mixture output.
    """
    section_3 = sections.get(3)
    if section_3 is None:
        return ComplianceCheck(
            id="L5.section_3.h_codes_from_substance_data",
            passed=False,
            detail="section 3 is absent, so its component H-codes could not be compared",
        )
    if substances is None:
        return ComplianceCheck(
            id="L5.section_3.h_codes_from_substance_data",
            passed=False,
            detail=(
                "could not be checked: the resolved substance records were not supplied, so "
                "there is nothing to compare Section 3's component H-codes against. A check "
                "that did not run is not a check that passed"
            ),
        )

    lookup = {key.strip().casefold(): record for key, record in substances.items()}
    wrong: list[str] = []
    for entry in section_3.components:
        record = lookup.get(entry.iupac_name.strip().casefold())
        resolved = (
            {item.h_code for item in record.classifications if item.h_code}
            if record is not None
            else set()
        )
        invented = sorted(set(entry.h_codes) - resolved)
        if invented:
            wrong.append(
                f"{entry.iupac_name!r} is listed with {invented}, which the data layer "
                "did not resolve for it"
            )
    return ComplianceCheck(
        id="L5.section_3.h_codes_from_substance_data",
        passed=not wrong,
        detail="; ".join(wrong)
        or f"every H-code on {len(section_3.components)} component(s) comes from its record",
    )


def _check_no_unresolved_failures(issues: Sequence[VerificationIssue]) -> ComplianceCheck:
    """No L0 to L3 error may still be outstanding."""
    outstanding = [
        issue
        for issue in issues
        if issue.severity == "error" and issue.layer in DETERMINISTIC_LAYERS
    ]
    if not outstanding:
        return ComplianceCheck(
            id="L5.verification.no_unresolved_failures",
            passed=True,
            detail="no L0-L3 failure is outstanding",
        )
    listed = ", ".join(
        f"{issue.layer} {issue.rule_id}"
        + (f" (section {issue.section})" if issue.section is not None else "")
        for issue in outstanding
    )
    return ComplianceCheck(
        id="L5.verification.no_unresolved_failures",
        passed=False,
        detail=f"{len(outstanding)} unresolved failure(s): {listed}",
    )


def _needs_review_sections(
    section_status: Mapping[int, SectionStatus],
    issues: Sequence[VerificationIssue],
    audit_findings: Sequence[VerificationIssue],
) -> dict[int, list[str]]:
    """Which sections need a human, and why, from the status map and the findings in them."""
    flagged = sorted(
        number for number, status in section_status.items() if status == "needs_review"
    )
    reasons: dict[int, list[str]] = {number: [] for number in flagged}
    for issue in (*issues, *audit_findings):
        if issue.section in reasons:
            reasons[issue.section].append(f"{issue.layer} {issue.rule_id}: {issue.message}")
    for found in reasons.values():
        if not found:
            found.append(
                "flagged needs_review after retries were exhausted; no issue was recorded "
                "against the section, which is itself worth a look"
            )
    return reasons


def _check_none_need_review(
    section_status: Mapping[int, SectionStatus],
    issues: Sequence[VerificationIssue],
    audit_findings: Sequence[VerificationIssue],
) -> ComplianceCheck:
    """A section still needing review keeps the document out of ``approved``."""
    flagged = _needs_review_sections(section_status, issues, audit_findings)
    if not flagged:
        return ComplianceCheck(
            id="L5.sections.none_need_review",
            passed=True,
            detail="no section is flagged needs_review",
        )
    listed = "; ".join(
        f"section {number}: {' | '.join(reasons)}" for number, reasons in sorted(flagged.items())
    )
    return ComplianceCheck(
        id="L5.sections.none_need_review",
        passed=False,
        detail=f"{len(flagged)} section(s) need review — {listed}",
    )


def _check_audit_findings_carried(
    audit_findings: Sequence[VerificationIssue], carried: Sequence[VerificationIssue]
) -> ComplianceCheck:
    """Every L4 finding must reach the output. None may be dropped quietly."""
    present = {_issue_key(issue) for issue in carried}
    dropped = [issue for issue in audit_findings if _issue_key(issue) not in present]
    if dropped:
        listed = ", ".join(issue.rule_id for issue in dropped)
        return ComplianceCheck(
            id="L5.audit.findings_carried",
            passed=False,
            detail=f"{len(dropped)} auditor finding(s) are missing from the output: {listed}",
        )
    return ComplianceCheck(
        id="L5.audit.findings_carried",
        passed=True,
        detail=f"all {len(audit_findings)} auditor finding(s) are carried into the output",
    )


def _issue_key(issue: VerificationIssue) -> tuple[Any, ...]:
    """What makes two issue records the same finding."""
    return (issue.layer, issue.section, issue.field, issue.rule_id, issue.message)


def _check_numeric(sections: Mapping[int, Any]) -> list[ComplianceCheck]:
    """Sections 8, 9 and 14: a number carries a source, an absence says so."""
    unsourced: list[str] = []
    unstated: list[str] = []
    for number in NUMERIC_SECTIONS:
        section = sections.get(number)
        if section is None:
            unstated.append(f"section {number} is absent")
            continue
        watched = NUMERIC_FIELDS[number]
        for name, value in section_fields(section).items():
            if watched is not None and name not in watched:
                continue
            for label, item in _entries(f"{number}.{name}", value):
                _judge_entry(label, item, unsourced, unstated)

    return [
        ComplianceCheck(
            id="L5.numeric.values_sourced",
            passed=not unsourced,
            detail="; ".join(unsourced)
            or f"every value in sections {list(NUMERIC_SECTIONS)} carries a SourceRef",
        ),
        ComplianceCheck(
            id="L5.numeric.absences_stated",
            passed=not unstated,
            detail="; ".join(unstated)
            or (
                f"every field in sections {list(NUMERIC_SECTIONS)} without a value opens "
                f"{NOT_DETERMINED_PREFIX!r} and states no number"
            ),
        ),
    ]


def _entries(label: str, value: Any) -> Iterable[tuple[str, Any]]:
    """One field, flattened to the entries a check looks at."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield f"{label}[{index}]", item
    else:
        yield label, value


def _judge_entry(label: str, item: Any, unsourced: list[str], unstated: list[str]) -> None:
    """Record what is wrong with one entry of a numeric section, if anything."""
    if isinstance(item, PropertyValue):
        has_value = item.value is not None or item.text is not None
        if has_value and item.source is None:
            unsourced.append(f"{label} {item.name!r} gives a value with no SourceRef")
        if not has_value:
            fault = _absence_fault(item.not_determined_reason or "")
            if fault:
                unstated.append(f"{label} {item.name!r} {fault}")
        return
    if isinstance(item, ExposureLimit):
        if item.value is not None and item.source is None:
            unsourced.append(
                f"{label} {item.component!r} {item.limit_type} gives {item.value} with no SourceRef"
            )
        if item.value is None:
            fault = _absence_fault(item.basis or "")
            if fault:
                unstated.append(f"{label} {item.component!r} {item.limit_type} {fault}")
        return
    if isinstance(item, NotDetermined):
        fault = _absence_fault(item.reason)
        if fault:
            unstated.append(f"{label} {fault}")
        return
    if isinstance(item, CitedText) and not item.citations:
        # Prose in a numeric section is advice, not a measurement, so it is not required to
        # carry a number's provenance — but it must still rest on something.
        unsourced.append(f"{label} states {item.text[:50]!r} with no citation")


def _absence_fault(text: str) -> str:
    """What is wrong with one stated absence, or an empty string when nothing is.

    Two conditions, and a field has to meet both: open with "Not determined —", so a reader
    knows at a glance there is no value here, and contain no number, so there is nothing in
    the sentence a reader could mistake for one. A field with a number in it needs a source,
    and a field with a source is not an absence.
    """
    if not text.startswith(NOT_DETERMINED_PREFIX):
        return f"states its absence as {text[:60]!r}, which does not open {NOT_DETERMINED_PREFIX!r}"
    if NUMBER_IN_TEXT_RE.search(text):
        return (
            f"has no SourceRef and states {text[:70]!r}, which contains a number; a value a "
            "reader could act on must carry a source, and an absence must carry none"
        )
    return ""


def _all_gaps(
    classification: MixtureClassification, resolver_gaps: Sequence[DataGap]
) -> list[DataGap]:
    """Every data gap, the rule engine's and the resolver's, deduplicated in order."""
    collected: list[DataGap] = []
    seen: set[tuple[str, str | None, str]] = set()
    for gap in (*classification.data_gaps, *resolver_gaps):
        key = (gap.field, gap.component, gap.impact)
        if key in seen:
            continue
        seen.add(key)
        collected.append(gap)
    return collected


def _check_data_gaps(
    collected: Sequence[DataGap],
    classification: MixtureClassification,
    resolver_gaps: Sequence[DataGap],
) -> ComplianceCheck:
    """Every gap the resolver and the rule engine recorded must be in the report."""
    present = {(gap.field, gap.component, gap.impact) for gap in collected}
    missing = [
        f"{gap.field}" + (f" ({gap.component})" if gap.component else "")
        for gap in (*classification.data_gaps, *resolver_gaps)
        if (gap.field, gap.component, gap.impact) not in present
    ]
    return ComplianceCheck(
        id="L5.data_gaps.all_present",
        passed=not missing,
        detail=f"{len(missing)} gap(s) missing from the output: {', '.join(missing)}"
        if missing
        else (
            f"{len(collected)} data gap(s) carried into the output "
            f"({len(classification.data_gaps)} from the rule engine, "
            f"{len(resolver_gaps)} from the resolver)"
        ),
    )


# ==========================================================================================
# The optional LLM review
# ==========================================================================================


def _with_optional_review(
    report: FinalComplianceReport,
    sections: Mapping[int, Any],
    classification: MixtureClassification,
    reviewer: Any,
) -> FinalComplianceReport:
    """Add a model's notes, if there is a model. The status is already decided.

    The report is rebuilt rather than mutated, and only ``llm_review`` and ``llm_notes``
    change: the status and the checks are copied across untouched, so there is no code path
    on which a review can alter the verdict.
    """
    if reviewer is None:
        return report
    try:
        notes = list(reviewer.notes(sections, classification, report))
    except Exception as error:  # noqa: BLE001 - a failed review must not fail the document
        return report.model_copy(
            update={"llm_review": f"llm_review: failed ({type(error).__name__}: {error})"}
        )
    return report.model_copy(
        update={
            "llm_review": f"llm_review: {getattr(reviewer, 'model_name', 'llm')}, "
            f"{len(notes)} note(s), advisory only",
            "llm_notes": notes,
        }
    )


REVIEWER_PROMPT_VERSION = "v1"

REVIEWER_SYSTEM = """You add notes to a finished compliance report. You do not decide anything.

You are given the deterministic checks that have already run over a safety data sheet, the
classification the rule engine assigned, and the sections' contents. The verdict is already
settled and you cannot change it.

Write notes a human reviewer would want before issuing the sheet: a section that reads oddly,
advice that does not fit the hazards, something a check could not see. One sentence each, at
most five notes, and none at all if you have nothing worth saying.

Never assign, add, remove or question a hazard class, H-code, P-code, pictogram or signal
word: those are the rule engine's and are not yours to revisit. Never propose wording for a
section. Never say the document should pass or fail.
"""


class ComplianceNotes(BaseModel):
    """The notes a model review produced."""

    model_config = ConfigDict(extra="forbid")

    notes: list[str] = Field(
        default_factory=list, description="One sentence each, at most five, advisory only."
    )


class ComplianceReviewer:
    """Asks a model for advisory notes on a finished report.

    Deliberately not a judge. It is handed the report after the status has been decided, its
    only output is a list of sentences, and ``final_compliance`` copies those into the report
    without consulting them — so there is no path from this class to a verdict.
    """

    def __init__(self, client: Any, prompt_version: str = REVIEWER_PROMPT_VERSION) -> None:
        self.client = client
        self.prompt_version = prompt_version
        self.exhausted = False
        """True once every credentialled link was spent and the notes were skipped."""

    @property
    def model_name(self) -> str:
        """What the report records for the review."""
        if self.exhausted:
            return "no provider could answer; notes skipped"
        records = getattr(self.client, "records", None)
        if not records:
            return "configured model, not yet called"
        latest = records[-1]
        return f"{latest.provider}/{latest.model}" + (" (cached)" if latest.cache_hit else "")

    def notes(
        self,
        sections: Mapping[int, Any],
        classification: MixtureClassification,
        report: FinalComplianceReport,
    ) -> list[str]:
        """Up to five advisory sentences, or none when no credential could answer.

        These notes move no verdict — L5's status is decided by the deterministic checks
        above them — so an exhausted chain costs the run nothing but the notes themselves.
        Returning an empty list is the honest outcome: the sheet then says the model review
        produced no notes, rather than the run failing over an advisory step.
        """
        from sds_agent.agents.auditor import classification_summary
        from sds_agent.agents.sections import run_async
        from sds_agent.llm.client import AllProvidersExhausted

        checks = "\n".join(
            f"- {check.id}: {'passed' if check.passed else 'FAILED'} — {check.detail}"
            for check in report.checks
        )
        document = "\n".join(
            f"## SECTION {number}\n{sections[number].model_dump_json(indent=None)}"
            for number in sorted(sections)
        )
        try:
            answer = run_async(
                self.client.structured(
                    [
                        {"role": "system", "content": REVIEWER_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"## STATUS (already decided)\n{report.status}\n\n"
                                f"## DETERMINISTIC CHECKS\n{checks}\n\n"
                                "## CLASSIFICATION\n"
                                f"{classification_summary(classification)}\n\n"
                                f"## THE DOCUMENT\n{document}"
                            ),
                        },
                    ],
                    ComplianceNotes,
                    prompt_version=self.prompt_version,
                )
            )
        except AllProvidersExhausted:
            self.exhausted = True
            return []
        return list(answer.notes)[:5]


def configured_reviewer(settings: Any = None) -> ComplianceReviewer | None:
    """A reviewer when a provider key is configured, and None otherwise.

    Template mode is the default and needs no key, so the usual answer is None and the report
    records that the review was skipped.
    """
    from sds_agent.config import Settings
    from sds_agent.llm.client import LLMClient
    from sds_agent.llm.providers import NO_KEY_PROVIDERS

    active = settings or Settings()
    if active.LLM_PROVIDER in NO_KEY_PROVIDERS:
        return None
    return ComplianceReviewer(client=LLMClient(settings=active))
