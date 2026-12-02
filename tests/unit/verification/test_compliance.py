"""L5, the supervisor's final compliance check.

Every test starts from a sheet the template-mode graph really produced and then breaks one
thing about it, so a test can only pass by catching a fault in output the system actually
emits. The faults are the ones that matter: a hazard added to or removed from Section 2, a
missing section, a number with no source, a dropped finding, a dropped data gap.
"""

from typing import Any

import pytest

from sds_agent.models import (
    DataGap,
    ExposureLimit,
    MixtureClassification,
    PropertyValue,
    SourceRef,
    Statement,
    VerificationIssue,
)
from sds_agent.verification.compliance import (
    CHECK_IDS,
    TEMPLATE_REVIEW_NOTE,
    ComplianceReviewer,
    FinalComplianceReport,
    final_compliance,
    sections_of,
)
from tests.unit.verification.conftest import Case


def report_for(case: Case, **overrides: Any) -> FinalComplianceReport:
    """L5 over one case's real sheet, with anything a test wants changed.

    The resolved substance records are supplied by default because the graph supplies them:
    a Section 3 check that cannot run is a failed check, so leaving them out would put every
    test one failure away from the behaviour it is trying to measure.
    """
    arguments: dict[str, Any] = {
        "section_status": dict(case.sds.section_status),
        "issues": [],
        "audit_findings": [],
        "resolver_gaps": [],
        "substances": _substances(case),
    }
    sections = overrides.pop("sections", sections_of(case.sds))
    classification = overrides.pop("classification", case.classification)
    arguments.update(overrides)
    return final_compliance(sections, classification, **arguments)


def with_h_codes(classification: MixtureClassification, *codes: str) -> MixtureClassification:
    """A copy of a classification whose label carries exactly the given H-codes."""
    payload = classification.model_dump()
    payload["label"]["hazard_statements"] = [
        Statement(code=code, text="injected by a test").model_dump() for code in codes
    ]
    return MixtureClassification.model_validate(payload)


def issue(layer: str, section: int | None, rule_id: str, severity: str = "error") -> Any:
    """One verification issue, for a test that needs a finding to exist."""
    return VerificationIssue(
        layer=layer,  # type: ignore[arg-type]
        section=section,
        field=None,
        rule_id=rule_id,
        message=f"injected {rule_id}",
        severity=severity,  # type: ignore[arg-type]
    )


# ==========================================================================================
# The shape of the report
# ==========================================================================================


def test_a_clean_sheet_is_approved(irritant: Case) -> None:
    """Nothing wrong with the document, nothing raised against it: approved."""
    report = report_for(irritant)
    assert report.failed_check_ids == []
    assert report.status == "approved"
    assert report.approved is True
    assert report.reasons == []


def test_every_check_runs_on_every_document(irritant: Case) -> None:
    """The report is read by check id, so all of them are always present and in order."""
    report = report_for(irritant)
    assert [check.id for check in report.checks] == list(CHECK_IDS)
    assert all(check.detail.strip() for check in report.checks)


def test_the_substance_records_let_section_3_be_checked(irritant: Case) -> None:
    """With the resolved records supplied, the Section 3 check actually compares something."""
    report = report_for(irritant)
    check = report.check("L5.section_3.h_codes_from_substance_data")
    assert check.passed is True
    assert "could not be checked" not in check.detail
    assert "component(s) comes from its record" in check.detail


def test_section_3_unchecked_is_a_failure_not_a_pass(irritant: Case) -> None:
    """A check that could not run must never read as a check that passed."""
    report = report_for(irritant, substances=None)
    check = report.check("L5.section_3.h_codes_from_substance_data")
    assert check.passed is False
    assert "could not be checked" in check.detail
    assert report.status == "needs_review"


def _substances(case: Case) -> dict:
    """The substance records the graph would resolve for one case's mixture."""
    from sds_agent.graph.nodes import snapshot_provider

    return snapshot_provider()(case.mixture)


# ==========================================================================================
# The classification must be the rule engine's
# ==========================================================================================


def test_an_added_h_code_fails(irritant: Case) -> None:
    """A code on the sheet that the rule engine did not assign is a failure, not a note."""
    expected = [s.code for s in irritant.classification.label.hazard_statements]
    tampered = sections_of(irritant.sds)
    tampered[2] = tampered[2].model_copy(
        update={"classification": with_h_codes(irritant.classification, *expected, "H200")}
    )

    report = report_for(irritant, sections=tampered)
    check = report.check("L5.classification.matches_rule_engine")
    assert check.passed is False
    assert "added ['H200']" in check.detail
    assert report.status == "needs_review"


def test_a_removed_h_code_fails(irritant: Case) -> None:
    """A code the rule engine assigned may not be dropped from the sheet either."""
    expected = [s.code for s in irritant.classification.label.hazard_statements]
    assert len(expected) > 1
    tampered = sections_of(irritant.sds)
    tampered[2] = tampered[2].model_copy(
        update={"classification": with_h_codes(irritant.classification, *expected[1:])}
    )

    report = report_for(irritant, sections=tampered)
    check = report.check("L5.classification.matches_rule_engine")
    assert check.passed is False
    assert f"removed ['{expected[0]}']" in check.detail
    assert report.status == "needs_review"


def test_a_tampered_hazard_list_fails(irritant: Case) -> None:
    """The hazards themselves are compared, not only the label built from them."""
    tampered = sections_of(irritant.sds)
    payload = irritant.classification.model_dump()
    payload["hazards"] = payload["hazards"][1:]
    tampered[2] = tampered[2].model_copy(
        update={"classification": MixtureClassification.model_validate(payload)}
    )

    report = report_for(irritant, sections=tampered)
    assert report.check("L5.classification.matches_rule_engine").passed is False
    assert "hazards differ" in report.check("L5.classification.matches_rule_engine").detail


def test_a_changed_pictogram_fails(corrosive_aquatic: Case) -> None:
    """Pictograms are compared against the label builder's own output."""
    tampered = sections_of(corrosive_aquatic.sds)
    payload = corrosive_aquatic.classification.model_dump()
    payload["label"]["pictograms"] = ["GHS01"]
    tampered[2] = tampered[2].model_copy(
        update={"classification": MixtureClassification.model_validate(payload)}
    )

    detail = (
        report_for(corrosive_aquatic, sections=tampered)
        .check("L5.classification.matches_rule_engine")
        .detail
    )
    assert "pictograms differ" in detail


def test_a_changed_signal_word_fails(irritant: Case) -> None:
    """So is the signal word."""
    tampered = sections_of(irritant.sds)
    payload = irritant.classification.model_dump()
    payload["label"]["signal_word"] = (
        "Danger" if (irritant.classification.label.signal_word != "Danger") else "Warning"
    )
    tampered[2] = tampered[2].model_copy(
        update={"classification": MixtureClassification.model_validate(payload)}
    )

    detail = (
        report_for(irritant, sections=tampered)
        .check("L5.classification.matches_rule_engine")
        .detail
    )
    assert "signal word differs" in detail


def test_a_rewritten_statement_fails(irritant: Case) -> None:
    """The published wording is part of the statement; paraphrasing it is a difference."""
    tampered = sections_of(irritant.sds)
    payload = irritant.classification.model_dump()
    payload["label"]["hazard_statements"][0]["text"] = "Mildly unpleasant"
    tampered[2] = tampered[2].model_copy(
        update={"classification": MixtureClassification.model_validate(payload)}
    )

    detail = (
        report_for(irritant, sections=tampered)
        .check("L5.classification.matches_rule_engine")
        .detail
    )
    assert "wording differs" in detail


def test_an_invented_component_h_code_fails(irritant: Case) -> None:
    """Section 3's per-component codes must come from the records the data layer resolved."""
    tampered = sections_of(irritant.sds)
    components = [entry.model_copy() for entry in tampered[3].components]
    components[0] = components[0].model_copy(update={"h_codes": [*components[0].h_codes, "H200"]})
    tampered[3] = tampered[3].model_copy(update={"components": components})

    report = report_for(irritant, sections=tampered)
    check = report.check("L5.section_3.h_codes_from_substance_data")
    assert check.passed is False
    assert "H200" in check.detail


# ==========================================================================================
# Structure
# ==========================================================================================


@pytest.mark.parametrize("missing", [1, 7, 16])
def test_a_missing_section_fails(irritant: Case, missing: int) -> None:
    """A document with fifteen sections is not a safety data sheet."""
    sections = sections_of(irritant.sds)
    del sections[missing]

    report = report_for(irritant, sections=sections)
    check = report.check("L5.sections.all_present")
    assert check.passed is False
    assert f"[{missing}]" in check.detail
    assert report.status == "needs_review"


def test_a_section_in_the_wrong_slot_fails(irritant: Case) -> None:
    """Annex 4 order means each number carries the content Annex 4 puts under it."""
    sections = sections_of(irritant.sds)
    sections[7] = sections[5]

    report = report_for(irritant, sections=sections)
    check = report.check("L5.sections.annex_4_order")
    assert check.passed is False
    assert "section 7 holds FireFighting" in check.detail


def test_a_missing_section_2_is_reported_once_per_check(irritant: Case) -> None:
    """A check that cannot run says so rather than passing by accident."""
    sections = sections_of(irritant.sds)
    del sections[2]
    del sections[3]

    report = report_for(irritant, sections=sections)
    assert report.check("L5.classification.matches_rule_engine").passed is False
    assert report.check("L5.section_3.h_codes_from_substance_data").passed is False


# ==========================================================================================
# Outstanding failures, sections needing review, auditor findings
# ==========================================================================================


@pytest.mark.parametrize("layer", ["L0", "L1", "L2", "L3"])
def test_an_outstanding_deterministic_error_fails(irritant: Case, layer: str) -> None:
    """A document with an unresolved L0 to L3 failure cannot be approved."""
    report = report_for(irritant, issues=[issue(layer, 4, f"{layer}.injected")])
    check = report.check("L5.verification.no_unresolved_failures")
    assert check.passed is False
    assert f"{layer} {layer}.injected" in check.detail
    assert report.status == "needs_review"


def test_a_warning_does_not_block(irritant: Case) -> None:
    """A warning is for a reviewer to read, not a reason to refuse the document."""
    report = report_for(
        irritant, issues=[issue("L3", 4, "L3.index.unavailable", severity="warning")]
    )
    assert report.check("L5.verification.no_unresolved_failures").passed is True
    assert report.status == "approved"


def test_a_needs_review_section_is_listed_with_its_reasons(irritant: Case) -> None:
    """A section the retries could not fix is named, with what went wrong in it."""
    status = {**irritant.sds.section_status, 4: "needs_review"}
    report = report_for(
        irritant,
        section_status=status,
        issues=[issue("L3", 4, "L3.citation.unknown_section")],
    )

    assert report.status == "needs_review"
    assert report.check("L5.sections.none_need_review").passed is False
    assert 4 in report.needs_review_sections
    assert "L3.citation.unknown_section" in " ".join(report.needs_review_sections[4])


def test_a_needs_review_section_with_no_issue_still_says_why(irritant: Case) -> None:
    """A flag with nothing behind it is itself worth reporting."""
    status = {**irritant.sds.section_status, 9: "needs_review"}
    report = report_for(irritant, section_status=status)
    assert "retries were exhausted" in " ".join(report.needs_review_sections[9])


def test_a_blocking_auditor_finding_gives_needs_review(irritant: Case) -> None:
    """An L4 error never fails a check, but it does keep the document out of approved."""
    finding = issue("L4", 9, "L4.auditor.hazard_misstated", severity="error")
    report = report_for(irritant, audit_findings=[finding], output_issues=[finding])

    assert report.failed_check_ids == [], "an opinion cannot fail a deterministic check"
    assert report.deterministic_passed is True
    assert report.status == "needs_review"
    assert report.blocking_audit_findings == [finding]
    assert any("blocking finding" in reason for reason in report.reasons)


def test_an_advisory_auditor_finding_is_reported_and_does_not_block(irritant: Case) -> None:
    """The auditor's own severity decides: a note is for a reader, not a veto.

    This is what every template-mode sheet looks like — the completeness and duplicate-prose
    findings are warnings and notes — so if an advisory finding blocked, nothing this system
    produces could ever be approved.
    """
    finding = issue("L4", 9, "L4.auditor.many_fields_undetermined", severity="warning")
    report = report_for(irritant, audit_findings=[finding], output_issues=[finding])

    assert report.status == "approved"
    assert report.advisory_audit_findings == [finding]
    assert report.blocking_audit_findings == []
    assert finding in report.audit_findings, "reported in the output even though it does not block"
    assert report.reasons == []


def test_a_dropped_auditor_finding_fails(irritant: Case) -> None:
    """A finding that does not reach the output is exactly what L5 exists to catch."""
    finding = issue("L4", 9, "L4.auditor.many_fields_undetermined", severity="warning")
    report = report_for(irritant, audit_findings=[finding], output_issues=[])

    check = report.check("L5.audit.findings_carried")
    assert check.passed is False
    assert "L4.auditor.many_fields_undetermined" in check.detail
    assert report.audit_findings == [finding]


# ==========================================================================================
# Numbers in Sections 8, 9 and 14
# ==========================================================================================


def test_an_exposure_limit_without_a_source_fails(irritant: Case) -> None:
    """A number a reader could act on must say where it came from."""
    sections = sections_of(irritant.sds)
    sections[8] = sections[8].model_copy(
        update={
            "control_parameters": [
                ExposureLimit(
                    component="hydrogen chloride",
                    limit_type="TWA",
                    value=2.0,
                    unit="ppm",
                    basis="injected by a test",
                    source=None,
                )
            ]
        }
    )

    report = report_for(irritant, sections=sections)
    check = report.check("L5.numeric.values_sourced")
    assert check.passed is False
    assert "no SourceRef" in check.detail
    assert report.status == "needs_review"


def test_a_sourced_exposure_limit_passes(irritant: Case) -> None:
    """The same number with a source is fine: the check is about provenance, not numbers."""
    sections = sections_of(irritant.sds)
    sections[8] = sections[8].model_copy(
        update={
            "control_parameters": [
                ExposureLimit(
                    component="hydrogen chloride",
                    limit_type="TWA",
                    value=2.0,
                    unit="ppm",
                    basis="injected by a test",
                    source=SourceRef(source_type="curated", reference="a published list"),
                )
            ]
        }
    )
    assert report_for(irritant, sections=sections).check("L5.numeric.values_sourced").passed


def test_a_section_9_property_without_a_source_fails(irritant: Case) -> None:
    """Section 9 is where an invented number would do the most damage."""
    sections = sections_of(irritant.sds)
    properties = [prop.model_dump() for prop in sections[9].properties]
    properties[0] = {"name": properties[0]["name"], "value": 7.0, "unit": "pH", "source": None}
    sections[9] = sections[9].model_copy(
        update={"properties": [PropertyValue.model_construct(**prop) for prop in properties]}
    )

    check = report_for(irritant, sections=sections).check("L5.numeric.values_sourced")
    assert check.passed is False
    assert "with no SourceRef" in check.detail


def test_a_section_9_property_with_neither_value_nor_reason_fails(irritant: Case) -> None:
    """An empty property that does not say why is a question that reads as answered."""
    sections = sections_of(irritant.sds)
    properties = list(sections[9].properties)
    properties[0] = PropertyValue.model_construct(name="pH", value=None, source=None)
    sections[9] = sections[9].model_copy(update={"properties": properties})

    check = report_for(irritant, sections=sections).check("L5.numeric.absences_stated")
    assert check.passed is False
    assert "does not open 'Not determined \u2014'" in check.detail


def test_an_absence_that_states_a_number_fails(irritant: Case) -> None:
    """ "Not determined — 5 ppm" is a number with no source wearing an absence's clothes.

    Whichever half of that sentence a reader believes, the field is wrong: either there is a
    value and it has nothing behind it, or there is none and the sheet prints one anyway.
    """
    sections = sections_of(irritant.sds)
    sections[14] = sections[14].model_copy(
        update={
            "un_number": sections[14].un_number.model_copy(
                update={"reason": "Not determined \u2014 5 ppm"}
            )
        }
    )

    check = report_for(irritant, sections=sections).check("L5.numeric.absences_stated")
    assert check.passed is False
    assert "contains a number" in check.detail
    assert report_for(irritant, sections=sections).status == "needs_review"


def test_a_section_9_absence_that_states_a_number_fails(irritant: Case) -> None:
    """The same rule on a property, which is where a stray figure would be read as data."""
    sections = sections_of(irritant.sds)
    properties = list(sections[9].properties)
    properties[0] = PropertyValue(
        name="pH", not_determined_reason="Not determined \u2014 approximately 5 ppm expected"
    )
    sections[9] = sections[9].model_copy(update={"properties": properties})

    check = report_for(irritant, sections=sections).check("L5.numeric.absences_stated")
    assert check.passed is False
    assert "contains a number" in check.detail


def test_an_absence_that_does_not_say_so_fails(irritant: Case) -> None:
    """Sections 8, 9 and 14 state an absence in a form a reader recognises."""
    sections = sections_of(irritant.sds)
    sections[14] = sections[14].model_copy(
        update={"un_number": sections[14].un_number.model_copy(update={"reason": "n/a"})}
    )

    check = report_for(irritant, sections=sections).check("L5.numeric.absences_stated")
    assert check.passed is False
    assert "'n/a'" in check.detail


# ==========================================================================================
# Data gaps
# ==========================================================================================


def test_resolver_gaps_are_carried_into_the_report(irritant: Case) -> None:
    """A gap the data layer recorded reaches the output, beside the rule engine's own."""
    gap = DataGap(
        field="acute_toxicity_estimate",
        component="water",
        impact="injected by a test",
        recommendation="supply the ATE",
    )
    report = report_for(irritant, resolver_gaps=[gap])

    assert gap in report.data_gaps
    check = report.check("L5.data_gaps.all_present")
    assert check.passed is True
    assert "1 from the resolver" in check.detail
    assert report.status == "approved"


def test_every_rule_engine_gap_is_carried(cmr: Case) -> None:
    """Whatever the engine recorded for a real mixture is in the report, in full."""
    report = report_for(cmr)
    assert [gap.model_dump() for gap in cmr.classification.data_gaps] == [
        gap.model_dump() for gap in report.data_gaps
    ]


def test_the_same_gap_from_both_sources_is_reported_once(irritant: Case) -> None:
    """A gap the resolver and the engine both recorded is one gap, not two."""
    gap = DataGap(field="ph", component="water", impact="same gap", recommendation="measure it")
    report = report_for(irritant, resolver_gaps=[gap, gap])
    assert [one for one in report.data_gaps if one == gap] == [gap]


# ==========================================================================================
# The optional LLM review
# ==========================================================================================


def test_without_a_key_the_review_is_skipped(irritant: Case) -> None:
    """Template mode is the default, and the report says so rather than staying silent."""
    report = report_for(irritant)
    assert report.llm_review == TEMPLATE_REVIEW_NOTE
    assert report.llm_notes == []


def test_the_review_can_only_add_notes(irritant: Case) -> None:
    """A model's opinion reaches the notes and nothing else, whatever it says."""
    report = report_for(irritant, reviewer=_OpinionatedReviewer())
    assert report.status == "approved"
    assert report.llm_notes == ["Section 9 is thin.", "The document should fail."]
    assert "2 note(s), advisory only" in report.llm_review


def test_a_review_cannot_rescue_a_failed_check(irritant: Case) -> None:
    """A model cannot turn needs_review into approved, which is the point of the layer."""
    sections = sections_of(irritant.sds)
    del sections[7]

    report = report_for(irritant, sections=sections, reviewer=_OpinionatedReviewer())
    assert report.status == "needs_review"
    assert report.failed_check_ids == ["L5.sections.all_present"]
    assert report.deterministic_passed is False
    assert report.llm_notes  # the notes are still kept


def test_a_failing_review_does_not_fail_the_document(irritant: Case) -> None:
    """A review that errors is a review that did not happen, not a compliance failure."""
    report = report_for(irritant, reviewer=_BrokenReviewer())
    assert report.status == "approved"
    assert "llm_review: failed (RuntimeError" in report.llm_review


def test_the_reviewer_names_the_model_it_has_not_called_yet() -> None:
    """The report must never imply a model reviewed something when none did."""
    assert "not yet called" in ComplianceReviewer(client=object()).model_name


class _OpinionatedReviewer:
    """A reviewer that tries to overturn the verdict. It must not be able to."""

    model_name = "fake/reviewer-1"

    def notes(self, sections: Any, classification: Any, report: Any) -> list[str]:
        """Two notes, one of them an attempt at a verdict."""
        return ["Section 9 is thin.", "The document should fail."]


class _BrokenReviewer:
    """A reviewer whose provider is down."""

    model_name = "fake/reviewer-1"

    def notes(self, sections: Any, classification: Any, report: Any) -> list[str]:
        """Fail the way a provider outage would."""
        raise RuntimeError("provider unavailable")


# ==========================================================================================
# Wired into the graph
# ==========================================================================================


def test_the_graph_runs_l5_after_the_auditor(irritant: Case) -> None:
    """L5 is a node, and it sees the audit: a finding raised at L4 is in its report."""
    from sds_agent.graph import NODE_ORDER, final_state

    assert NODE_ORDER.index("supervisor_final") > NODE_ORDER.index("auditor")
    state = final_state(irritant.mixture)
    report = state.final_compliance
    assert report is not None
    assert [check.id for check in report.checks] == list(CHECK_IDS)
    assert [finding.model_dump() for finding in report.audit_findings] == [
        finding.model_dump() for finding in state.audit_findings
    ]
    assert report.audit_findings, "the template auditor always has something to say"


def test_the_graph_carries_the_verdict_into_the_document(irritant: Case) -> None:
    """The document's own compliance field agrees with L5, and holds every finding."""
    from sds_agent.graph import final_state

    state = final_state(irritant.mixture)
    assert state.sds is not None and state.final_compliance is not None
    assert state.sds.compliance.passed is state.final_compliance.approved
    assert f"L5 {state.final_compliance.status}" in state.sds.compliance.summary
    assert state.final_compliance.check("L5.audit.findings_carried").passed is True


def test_the_graph_collects_the_resolver_data_gaps() -> None:
    """A gap the data layer recorded reaches L5, not only the rule engine's own."""
    from sds_agent.graph.nodes import resolver_gaps, snapshot_provider
    from tests.unit.verification.conftest import load_mixture

    mixture = load_mixture("m2_xylenes")
    substances = snapshot_provider()(mixture)
    expected = resolver_gaps(substances)
    assert expected, "m2's records carry data gaps, which is why it is used here"

    from sds_agent.graph import final_state

    report = final_state(mixture).final_compliance
    assert report is not None
    for gap in expected:
        assert gap in report.data_gaps
