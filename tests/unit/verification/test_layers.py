"""L0 to L3, each rule passing on a real sheet and failing on a tampered one.

The pass half matters as much as the fail half: a check that fires on correct output is worse
than no check, because it trains a reviewer to ignore the report.
"""

import pytest

from sds_agent.models import CitedText, NotDetermined, Statement, VerificationIssue
from sds_agent.verification import (
    CROSS_SECTION_RULES,
    SECTION_OWNERS,
    check_cross_section,
    check_grounding,
    check_rule_consistency,
    check_structure,
    errors,
    issues_by_agent,
    page_span,
    verify_sds,
    warnings,
)
from tests.unit.verification.conftest import Case


def rule_ids(issues: list[VerificationIssue]) -> set[str]:
    """The rule ids among a set of issues."""
    return {issue.rule_id for issue in issues}


def verify(case: Case, sds: object | None = None) -> list[VerificationIssue]:
    """Verify a sheet against its own mixture and classification."""
    return verify_sds(
        sds or case.sds,  # type: ignore[arg-type]
        case.classification,
        case.mixture,
    )


# ==========================================================================================
# L0 — structure
# ==========================================================================================


def test_a_real_sheet_has_no_structural_faults(irritant: Case) -> None:
    """The sheet the system produces passes L0 as it stands."""
    assert check_structure(irritant.sds, irritant.classification, irritant.mixture) == []


def test_a_missing_component_is_caught(irritant: Case) -> None:
    """Section 3 must list every component it was given."""
    payload = irritant.sds.model_dump()
    payload["section_3"]["components"] = payload["section_3"]["components"][:1]
    sds = type(irritant.sds).model_validate(payload)

    found = check_structure(sds, irritant.classification, irritant.mixture)
    assert "L0.composition.component_missing" in rule_ids(found)
    assert all(issue.section == 3 for issue in found)


def test_a_wrong_concentration_is_caught(irritant: Case) -> None:
    """A concentration that does not match the input would misstate the mixture."""
    payload = irritant.sds.model_dump()
    payload["section_3"]["components"][0]["concentration_pct"] = 99.0
    sds = type(irritant.sds).model_validate(payload)

    found = check_structure(sds, irritant.classification, irritant.mixture)
    assert "L0.composition.concentration_mismatch" in rule_ids(found)
    assert "99.0%" in next(
        issue.message for issue in found if issue.rule_id == "L0.composition.concentration_mismatch"
    )


def test_an_unexpected_component_is_caught(irritant: Case) -> None:
    """A component nobody supplied has no business in Section 3."""
    payload = irritant.sds.model_dump()
    payload["section_3"]["components"].append(
        {
            "display_name": "benzene",
            "iupac_name": "benzene",
            "cas": None,
            "concentration_pct": 1.0,
            "h_codes": [],
            "source": None,
        }
    )
    sds = type(irritant.sds).model_validate(payload)
    found = check_structure(sds, irritant.classification, irritant.mixture)
    assert "L0.composition.component_unexpected" in rule_ids(found)


def test_an_empty_cited_text_is_caught(irritant: Case) -> None:
    """Blank prose reads as an answered question; a real absence says why."""
    sds = irritant.with_text(4, "inhalation", "   ", "UN GHS Rev.11 Annex 3, P304+P340")
    found = check_structure(sds, irritant.classification, irritant.mixture)
    assert "L0.structure.empty_cited_text" in rule_ids(found)


def test_an_uncited_model_claim_is_caught(irritant: Case) -> None:
    """A model's prose with nothing behind it is a fault; the agents prevent it."""
    sds = irritant.with_text(4, "inhalation", "Give the patient milk.")
    found = check_structure(sds, irritant.classification, irritant.mixture)
    assert "L0.structure.uncited_llm_claim" in rule_ids(found)


def test_deterministic_text_may_be_uncited(irritant: Case) -> None:
    """The product name comes from the caller, and Section 15 discloses what was not checked.

    Neither is a claim about the mixture's hazards, so neither has a provision to cite.
    """
    found = check_structure(irritant.sds, irritant.classification, irritant.mixture)
    assert "L0.structure.uncited_llm_claim" not in rule_ids(found)
    assert not irritant.sds.section_1.product_identifier.citations


def test_a_property_value_without_a_source_is_refused_by_the_model(irritant: Case) -> None:
    """Section 9 is where an invented number would do the most damage, so the model blocks it.

    The first line of defence is the type: a sheet carrying such a value cannot be validated
    at all.
    """
    from pydantic import ValidationError

    payload = irritant.sds.model_dump()
    payload["section_9"]["properties"][0] = {
        "name": "pH",
        "value": 1.0,
        "unit": None,
        "text": None,
        "source": None,
        "not_determined_reason": None,
    }
    with pytest.raises(ValidationError, match="has a value but no source"):
        type(irritant.sds).model_validate(payload)


def test_a_property_value_without_a_source_is_caught_by_l0(irritant: Case) -> None:
    """L0 is the second line, for a sheet assembled without validation.

    A fault injector builds documents directly, so the check cannot rely on the validator
    having run.
    """
    from sds_agent.models import PhysicalChemical, PropertyValue

    unvalidated = PropertyValue.model_construct(
        name="pH", value=1.0, unit=None, text=None, source=None, not_determined_reason=None
    )
    sds = irritant.sds.model_copy(
        update={"section_9": PhysicalChemical.model_construct(properties=[unvalidated])}
    )
    found = check_structure(sds, irritant.classification, irritant.mixture)
    assert "L0.properties.value_without_source" in rule_ids(found)


def test_a_property_with_neither_value_nor_reason_is_caught_by_l0(irritant: Case) -> None:
    """An empty property must say why it is empty."""
    from sds_agent.models import PhysicalChemical, PropertyValue

    unvalidated = PropertyValue.model_construct(
        name="pH", value=None, unit=None, text=None, source=None, not_determined_reason=None
    )
    sds = irritant.sds.model_copy(
        update={"section_9": PhysicalChemical.model_construct(properties=[unvalidated])}
    )
    found = check_structure(sds, irritant.classification, irritant.mixture)
    assert "L0.properties.empty_without_reason" in rule_ids(found)


# ==========================================================================================
# L1 — rule consistency
# ==========================================================================================


def test_a_real_sheet_is_rule_consistent(corrosive_aquatic: Case) -> None:
    """The label the agents carried through is the label the builder produces."""
    assert check_rule_consistency(corrosive_aquatic.sds, corrosive_aquatic.classification) == []


def test_an_altered_hazard_list_is_caught(irritant: Case) -> None:
    """No agent may add, drop or change a hazard."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["hazards"].pop()
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.classification.hazards_altered" in rule_ids(found)


def test_a_changed_pictogram_is_caught(irritant: Case) -> None:
    """A pictogram is the most visible thing on a container."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["label"]["pictograms"] = ["GHS01"]
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.label.pictograms_mismatch" in rule_ids(found)


def test_a_changed_signal_word_is_caught(irritant: Case) -> None:
    """Danger and Warning are not interchangeable."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["label"]["signal_word"] = "Danger"
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.label.signal_word_mismatch" in rule_ids(found)


def test_a_missing_signal_word_is_caught(irritant: Case) -> None:
    """A classified mixture must signal it."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["label"]["signal_word"] = None
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert {"L1.label.signal_word_mismatch", "L1.label.signal_word_absent"} <= rule_ids(found)


def test_a_dropped_hazard_statement_is_caught(irritant: Case) -> None:
    """Every assigned hazard statement belongs on the label."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["label"]["hazard_statements"].pop()
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.label.hazard_statements_mismatch" in rule_ids(found)
    assert "missing" in next(
        issue.message for issue in found if issue.rule_id == "L1.label.hazard_statements_mismatch"
    )


def test_rewritten_statement_wording_is_caught(irritant: Case) -> None:
    """The statement text is published wording, not a paraphrase."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["label"]["hazard_statements"][0]["text"] = (
        "Slightly irritating, probably fine"
    )
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.label.hazard_statements_mismatch" in rule_ids(found)


def test_an_added_precautionary_statement_is_caught(irritant: Case) -> None:
    """A P-code belonging to no hazard on the label is advice for another product."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["label"]["precautionary_statements"].append(
        Statement(code="P401", text="Store in accordance with local regulation.").model_dump()
    )
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert {
        "L1.label.precautionary_statements_mismatch",
        "L1.label.precautionary_not_warranted",
    } <= rule_ids(found)


def test_pictogram_precedence_is_checked(irritant: Case) -> None:
    """The exclamation mark never sits beside the skull."""
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"]["label"]["pictograms"] = ["GHS06", "GHS07"]
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.label.pictogram_precedence" in rule_ids(found)


def test_statement_redundancy_is_checked(corrosive_aquatic: Case) -> None:
    """H318 beside H314, or H400 beside H410, must be omitted."""
    payload = corrosive_aquatic.sds.model_dump()
    statements = payload["section_2"]["classification"]["label"]["hazard_statements"]
    statements.append(Statement(code="H318", text="Causes serious eye damage").model_dump())
    sds = type(corrosive_aquatic.sds).model_validate(payload)
    found = check_rule_consistency(sds, corrosive_aquatic.classification)
    assert "L1.label.statement_redundancy" in rule_ids(found)


def test_an_unclassified_h_code_in_prose_is_caught(irritant: Case) -> None:
    """Prose is the one place a hazard could be asserted without touching a field."""
    sds = irritant.with_text(
        4, "inhalation", "This mixture is H350.", "UN GHS Rev.11 Annex 3, P304+P340"
    )
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.prose.h_code_not_classified" in rule_ids(found)
    assert (
        next(issue for issue in found if issue.rule_id == "L1.prose.h_code_not_classified").section
        == 4
    )


def test_a_classified_h_code_in_prose_is_allowed(irritant: Case) -> None:
    """Describing a hazard the engine assigned is the agents' job."""
    code = irritant.classification.hazards[0].h_code
    sds = irritant.with_text(
        4, "inhalation", f"Effects of {code}.", "UN GHS Rev.11 Annex 3, P304+P340"
    )
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.prose.h_code_not_classified" not in rule_ids(found)


def test_an_unwarranted_signal_word_is_caught(irritant: Case) -> None:
    """No hazards means no signal word."""
    from sds_agent.models import LabelElements, MixtureClassification

    unclassified = MixtureClassification(
        rule_pack=irritant.classification.rule_pack,
        hazards=[],
        label=LabelElements(signal_word="Danger"),
        data_gaps=[],
    )
    payload = irritant.sds.model_dump()
    payload["section_2"]["classification"] = unclassified.model_dump()
    sds = type(irritant.sds).model_validate(payload)
    found = check_rule_consistency(sds, unclassified)
    assert "L1.label.signal_word_unwarranted" in rule_ids(found)


# ==========================================================================================
# L2 — cross-section consistency
# ==========================================================================================


@pytest.mark.parametrize(
    ("fixture_name", "rule_id"),
    [
        ("flammable", "L2.flammable.fire_fighting_media"),
        ("flammable", "L2.flammable.handling_keeps_from_ignition"),
        ("flammable", "L2.flammable.conditions_to_avoid"),
        ("corrosive_aquatic", "L2.corrosive.first_aid_skin"),
        ("corrosive_aquatic", "L2.corrosive.skin_protection"),
        ("corrosive_aquatic", "L2.eye_damage.first_aid_eye"),
        ("corrosive_aquatic", "L2.eye_damage.eye_protection"),
        ("corrosive_aquatic", "L2.aquatic.ecotoxicity"),
        ("corrosive_aquatic", "L2.aquatic.environmental_precautions"),
        ("corrosive_aquatic", "L2.aquatic.disposal"),
        ("inhalation", "L2.inhalation.first_aid_inhalation"),
        ("inhalation", "L2.inhalation.respiratory_protection"),
        ("cmr", "L2.cmr.toxicological_summary"),
        ("cmr", "L2.cmr.skin_protection"),
        ("cmr", "L2.acute_toxicity.estimates_reported"),
        ("eye_damage", "L2.eye_damage.first_aid_eye"),
        ("eye_damage", "L2.eye_damage.eye_protection"),
    ],
)
def test_each_cross_section_rule_passes_on_a_real_sheet(
    request: pytest.FixtureRequest, fixture_name: str, rule_id: str
) -> None:
    """Every rule is satisfied by the sheet the system produces for a mixture that triggers it."""
    case: Case = request.getfixturevalue(fixture_name)
    found = check_cross_section(case.sds, case.classification)
    assert rule_id not in rule_ids(found), (
        f"{rule_id} fires on the real {case.name} sheet, which would train a reviewer to "
        "ignore the report"
    )


@pytest.mark.parametrize(
    ("fixture_name", "rule_id", "section", "field"),
    [
        ("flammable", "L2.flammable.fire_fighting_media", 5, "suitable_media"),
        ("flammable", "L2.flammable.conditions_to_avoid", 10, "conditions_to_avoid"),
        ("corrosive_aquatic", "L2.corrosive.first_aid_skin", 4, "skin_contact"),
        ("corrosive_aquatic", "L2.corrosive.skin_protection", 8, "skin_protection"),
        ("corrosive_aquatic", "L2.eye_damage.first_aid_eye", 4, "eye_contact"),
        ("corrosive_aquatic", "L2.eye_damage.eye_protection", 8, "eye_protection"),
        ("corrosive_aquatic", "L2.aquatic.ecotoxicity", 12, "ecotoxicity"),
        (
            "corrosive_aquatic",
            "L2.aquatic.environmental_precautions",
            6,
            "environmental_precautions",
        ),
        ("corrosive_aquatic", "L2.aquatic.disposal", 13, "disposal_methods"),
        ("inhalation", "L2.inhalation.first_aid_inhalation", 4, "inhalation"),
        ("inhalation", "L2.inhalation.respiratory_protection", 8, "respiratory_protection"),
        ("cmr", "L2.cmr.skin_protection", 8, "skin_protection"),
    ],
)
def test_each_cross_section_rule_fails_when_its_field_is_blanked(
    request: pytest.FixtureRequest,
    fixture_name: str,
    rule_id: str,
    section: int,
    field: str,
) -> None:
    """Removing the field the rule protects makes exactly that rule fire."""
    case: Case = request.getfixturevalue(fixture_name)
    sds = case.blanked(section, field)
    found = check_cross_section(sds, case.classification)
    assert rule_id in rule_ids(found)
    issue = next(one for one in found if one.rule_id == rule_id)
    assert issue.section == section
    assert issue.field == field
    assert issue.layer == "L2"


def test_the_flammable_handling_rule_fails_without_ignition_advice(flammable: Case) -> None:
    """Prose that neither cites P210 nor mentions ignition does not satisfy the rule."""
    sds = flammable.with_text(
        7, "safe_handling", "Handle carefully.", "UN GHS Rev.11 Annex 3, P280"
    )
    found = check_cross_section(sds, flammable.classification)
    assert "L2.flammable.handling_keeps_from_ignition" in rule_ids(found)


def test_the_flammable_handling_rule_passes_on_a_mention(flammable: Case) -> None:
    """Addressing ignition in words satisfies it even without the P-code."""
    sds = flammable.with_text(
        7,
        "safe_handling",
        "Keep away from heat and open flame.",
        "UN GHS Rev.11 Annex 3, P280",
    )
    found = check_cross_section(sds, flammable.classification)
    assert "L2.flammable.handling_keeps_from_ignition" not in rule_ids(found)


def test_an_empty_toxicological_summary_is_caught_for_a_cmr(cmr: Case) -> None:
    """A CMR classification must be described, not only labelled."""
    sds = cmr.tampered(11, "summaries", [])
    found = check_cross_section(sds, cmr.classification)
    assert "L2.cmr.toxicological_summary" in rule_ids(found)


def test_missing_acute_toxicity_estimates_are_caught(cmr: Case) -> None:
    """Where the engine derived an ATE, Section 11 must report it."""
    sds = cmr.tampered(11, "acute_toxicity_estimates", [])
    found = check_cross_section(sds, cmr.classification)
    assert "L2.acute_toxicity.estimates_reported" in rule_ids(found)


def test_a_transport_entry_is_caught(irritant: Case) -> None:
    """Section 14 must stay empty: a shipper would act on a UN number."""
    sds = irritant.with_text(14, "un_number", "UN1789", "UN GHS Rev.11 Annex 3, P304+P340")
    found = check_cross_section(sds, irritant.classification)
    assert "L2.transport.out_of_scope" in rule_ids(found)


def test_rules_do_not_fire_for_hazards_the_mixture_does_not_have(irritant: Case) -> None:
    """An irritant is not corrosive, so the corrosion rules stay silent.

    This is the half that keeps the table honest: hydrochloric acid 10% leaves several of the
    protected fields blank, and that is correct for its classification.
    """
    found = rule_ids(check_cross_section(irritant.sds, irritant.classification))
    assert "L2.corrosive.first_aid_skin" not in found
    assert "L2.aquatic.ecotoxicity" not in found
    assert "L2.cmr.toxicological_summary" not in found
    assert "L2.acute_toxicity.estimates_reported" not in found


def test_an_eye_only_hazard_does_not_require_skin_first_aid(eye_damage: Case) -> None:
    """H318 without H314 is an eye hazard, and GHS assigns it no skin first-aid statement.

    Requiring one would make a rule the system could never satisfy for this classification.
    """
    codes = {s.code for s in eye_damage.classification.label.hazard_statements}
    assert "H318" in codes and "H314" not in codes
    found = rule_ids(check_cross_section(eye_damage.sds, eye_damage.classification))
    assert "L2.corrosive.first_aid_skin" not in found


def test_every_rule_in_the_table_is_reachable() -> None:
    """A rule no classification can trigger is a rule nobody checks."""
    for rule in CROSS_SECTION_RULES:
        assert rule.always or rule.h_codes or rule.h_code_prefixes or rule.hazard_classes, (
            f"{rule.rule_id} has no trigger"
        )
        assert rule.reason.strip(), f"{rule.rule_id} has no stated reason"
        assert rule.rule_id.startswith("L2.")


# ==========================================================================================
# L3 — grounding
# ==========================================================================================


def test_a_real_sheet_is_grounded(irritant: Case) -> None:
    """Template prose cites Annex 3 statement codes, all of which resolve."""
    assert check_grounding(irritant.sds) == []


def test_an_invalid_statement_code_is_caught(irritant: Case) -> None:
    """A P-code that does not exist cannot be checked by a reader."""
    sds = irritant.with_text(4, "inhalation", "Move to fresh air.", "UN GHS Rev.11 Annex 3, P999")
    found = check_grounding(sds)
    assert "L3.citation.unknown_statement_code" in rule_ids(found)


def test_an_unparseable_citation_is_caught(irritant: Case) -> None:
    """A citation that is not in a recognised form points at nothing."""
    sds = irritant.with_text(4, "inhalation", "Move to fresh air.", "see the standard")
    found = check_grounding(sds)
    assert "L3.citation.unparseable" in rule_ids(found)


def test_a_source_citation_is_not_a_broken_provision(irritant: Case) -> None:
    """Section 15 names its sources, which are not passages with page numbers."""
    citations = [
        citation for entry in irritant.sds.section_15.regulations for citation in entry.citations
    ]
    assert citations, "Section 15 should state what the classification rests on"
    assert check_grounding(irritant.sds) == []


def test_purple_book_citations_report_that_they_were_not_checked(irritant: Case) -> None:
    """With no index there is no way to verify a provision, and the report says so."""
    sds = irritant.with_text(
        4, "inhalation", "Move to fresh air.", "UN GHS Rev.11 §3.2.3.3, p. 135"
    )
    found = check_grounding(sds, retriever=None)
    assert "L3.index.unavailable" in rule_ids(found)
    assert all(issue.severity == "warning" for issue in found)


def test_an_unknown_section_id_is_caught(irritant: Case) -> None:
    """A provision that is not in the book cannot support anything."""
    sds = irritant.with_text(4, "inhalation", "Move to fresh air.", "UN GHS Rev.11 §9.9.9, p. 1")
    found = check_grounding(sds, retriever=_StubRetriever({}))
    assert "L3.citation.unknown_section" in rule_ids(found)


def test_a_page_mismatch_is_caught(irritant: Case) -> None:
    """A citation whose page is wrong sends a reviewer to the wrong page."""
    sds = irritant.with_text(
        4, "inhalation", "Move to fresh air.", "UN GHS Rev.11 §3.2.3.3, p. 999"
    )
    found = check_grounding(sds, retriever=_StubRetriever({"3.2.3.3": "135"}))
    assert "L3.citation.page_mismatch" in rule_ids(found)
    assert "135" in next(
        issue.message for issue in found if issue.rule_id == "L3.citation.page_mismatch"
    )


# ``Table 3.4.8`` as the real index holds it: one provision, three chunks, each with its own
# page range. The gap matters — nothing in the index says the table is printed on 188 or 197.
TABLE_3_4_8 = ["189", "190", "191-195"]


@pytest.mark.parametrize("page", ["189", "190", "191-195", "191", "193", "195", "192-194"])
def test_a_page_inside_any_chunk_of_the_section_passes(irritant: Case, page: str) -> None:
    """A provision split across pages is citable on any page it is printed on.

    Two ways a correct citation used to fail. Pages 190 and 191-195 are chunks of their own,
    so a label compared against the *first* chunk's pages failed them; and 193 is a page of
    the 191-195 chunk, so it failed a comparison against every chunk's label. The cited page
    is the page a reviewer is sent to, so the question is whether the provision is printed
    there — which a test for label equality cannot answer.
    """
    retriever = _StubRetriever({"Table 3.4.8": TABLE_3_4_8})
    sds = irritant.with_text(
        4, "inhalation", "See the table.", f"UN GHS Rev.11 Table 3.4.8, p. {page}"
    )
    assert check_grounding(sds, retriever=retriever) == [], page


@pytest.mark.parametrize("page", ["188", "197", "999"])
def test_a_page_outside_every_chunk_of_the_section_fails(irritant: Case, page: str) -> None:
    """The check is not weakened: before the first chunk and after the last are both wrong."""
    retriever = _StubRetriever({"Table 3.4.8": TABLE_3_4_8})
    sds = irritant.with_text(
        4, "inhalation", "See the table.", f"UN GHS Rev.11 Table 3.4.8, p. {page}"
    )
    found = check_grounding(sds, retriever=retriever)
    assert "L3.citation.page_mismatch" in rule_ids(found), page
    assert "pages 189, 190, 191-195" in _mismatch(found), "every page it is printed on"


@pytest.mark.parametrize("pages", ["189-195", "190-192", "187-189"])
def test_a_cited_range_spanning_a_gap_between_chunks_fails(irritant: Case, pages: str) -> None:
    """A range has to lie inside one chunk, because it claims every page it covers.

    The index holds 189, 190 and 191-195 and no chunk spanning them, so 189-195 claims one
    provision running the whole way; 190-192 crosses out of one chunk into the next; 187-189
    reaches back to a page the table is not on. None of the three is a span the index records.
    """
    retriever = _StubRetriever({"Table 3.4.8": TABLE_3_4_8})
    sds = irritant.with_text(
        4, "inhalation", "See the table.", f"UN GHS Rev.11 Table 3.4.8, p. {pages}"
    )
    found = check_grounding(sds, retriever=retriever)
    assert "L3.citation.page_mismatch" in rule_ids(found), pages


def test_an_unreadable_page_in_the_index_is_reported_not_stepped_over(irritant: Case) -> None:
    """A chunk whose pages cannot be read cannot confirm a citation.

    Passing the citation would turn an unreadable index into a verified claim, and raising
    would take a whole document down over one malformed page label. It is reported as the page
    mismatch it is, naming what the index actually held.
    """
    retriever = _StubRetriever({"Table 3.4.8": ["front matter", "195-191"]})
    sds = irritant.with_text(4, "inhalation", "See the table.", "UN GHS Rev.11 Table 3.4.8, p. 193")
    found = check_grounding(sds, retriever=retriever)
    assert "L3.citation.page_mismatch" in rule_ids(found)
    assert "no readable page" in _mismatch(found)
    assert "'front matter'" in _mismatch(found) and "'195-191'" in _mismatch(found)


def test_a_page_label_is_read_as_the_span_it_covers() -> None:
    """The comparison is numeric, so the labels have to parse to numbers first.

    A reversed range is rejected rather than silently swapped: nothing in the index writes
    one, so a label that reads backwards means the page data is wrong, not that the format
    varies.
    """
    assert page_span("135") == (135, 135)
    assert page_span("191-195") == (191, 195)
    assert page_span(" 74-75 ") == (74, 75)
    assert page_span("front matter") is None
    assert page_span("") is None
    assert page_span("195-191") is None


def _mismatch(found: list[VerificationIssue]) -> str:
    """The message of the first page-mismatch issue."""
    return next(issue.message for issue in found if issue.rule_id == "L3.citation.page_mismatch")


def test_an_unknown_section_is_still_unknown_however_many_pages_are_given(
    irritant: Case,
) -> None:
    """Listing the pages of a section changes nothing about a section that does not exist."""
    sds = irritant.with_text(4, "inhalation", "Move to fresh air.", "UN GHS Rev.11 §9.9.9, p. 1")
    found = check_grounding(sds, retriever=_StubRetriever({"3.2.3.3": ["135", "136"]}))
    assert "L3.citation.unknown_section" in rule_ids(found)
    assert "L3.citation.page_mismatch" not in rule_ids(found)


def test_a_correct_provision_citation_passes(irritant: Case) -> None:
    """The section exists and the page agrees, so nothing is reported."""
    sds = irritant.with_text(
        4, "inhalation", "Move to fresh air.", "UN GHS Rev.11 §3.2.3.3, p. 135"
    )
    assert check_grounding(sds, retriever=_StubRetriever({"3.2.3.3": "135"})) == []


def test_a_table_citation_is_recognised(irritant: Case) -> None:
    """Tables are cited by name rather than with a section sign."""
    sds = irritant.with_text(4, "inhalation", "See the table.", "UN GHS Rev.11 Table 3.2.3, p. 136")
    assert check_grounding(sds, retriever=_StubRetriever({"Table 3.2.3": "136"})) == []


def test_an_annex_citation_carries_its_annex(irritant: Case) -> None:
    """The annexes renumber from scratch, so the annex is part of the lookup."""
    retriever = _StubRetriever({"3.3.2": "537"}, expect_annex=9)
    sds = irritant.with_text(
        4, "inhalation", "See the annex.", "UN GHS Rev.11 Annex 9 §3.3.2, p. 537"
    )
    assert check_grounding(sds, retriever=retriever) == []
    assert retriever.annexes == [9]


class _StubRetriever:
    """Answers the section lookups from a map of section id to the pages it is printed on.

    A value may be one page or several, because one provision is often several chunks: a
    section too long for the chunk budget, or a table continued over a page break, is indexed
    once per page range and each chunk carries its own citation.
    """

    def __init__(self, pages: dict[str, str | list[str]], expect_annex: int | None = None) -> None:
        self.pages = pages
        self.expect_annex = expect_annex
        self.annexes: list[int | None] = []

    def get_sections(self, section_id: str, annex: int | None = None) -> list[object]:
        """A stand-in chunk per page the section is printed on; empty when it is unknown."""
        self.annexes.append(annex)
        printed = self.pages.get(section_id)
        if printed is None:
            return []
        return [_chunk_on(page) for page in ([printed] if isinstance(printed, str) else printed)]

    def get_section(self, section_id: str, annex: int | None = None) -> object | None:
        """The first chunk of the section, as the real retriever's lookup returns one."""
        found = self.get_sections(section_id, annex=annex)
        return found[0] if found else None


def _chunk_on(page: str) -> object:
    """A stand-in chunk carrying only the page the check reads."""

    class _Chunk:
        """Only the attribute the check reads."""

    chunk = _Chunk()
    chunk.pages = page  # type: ignore[attr-defined]
    return chunk


# ==========================================================================================
# The verifier as a whole
# ==========================================================================================


def test_verify_sds_runs_on_a_finished_document(irritant: Case) -> None:
    """The entry point #18 will use: a whole sheet, verified on its own."""
    found = verify(irritant)
    assert errors(found) == []
    assert all(issue.layer in ("L0", "L1", "L2", "L3") for issue in found)


def test_issues_are_ordered_by_layer(corrosive_aquatic: Case) -> None:
    """The most structural problem is reported first."""
    sds = corrosive_aquatic.blanked(12, "ecotoxicity")
    payload = sds.model_dump()
    payload["section_3"]["components"] = []
    sds = type(corrosive_aquatic.sds).model_validate(payload)

    found = verify(corrosive_aquatic, sds)
    layers = [issue.layer for issue in found]
    assert layers == sorted(layers)
    assert layers[0] == "L0"


def test_the_verifier_never_edits_the_sheet(corrosive_aquatic: Case) -> None:
    """The one thing a verifier must not do."""
    before = corrosive_aquatic.sds.model_dump_json()
    verify(corrosive_aquatic)
    assert corrosive_aquatic.sds.model_dump_json() == before


def test_errors_and_warnings_are_separable(flammable: Case) -> None:
    """A warning must not block, and the split is what decides that."""
    sds = flammable.blanked(10, "conditions_to_avoid")
    found = verify(flammable, sds)
    assert "L2.flammable.conditions_to_avoid" in rule_ids(warnings(found))
    assert "L2.flammable.conditions_to_avoid" not in rule_ids(errors(found))


def test_issues_route_to_the_owning_agent(corrosive_aquatic: Case) -> None:
    """An error in Section 8 is the handling agent's to fix, and nobody else's."""
    sds = corrosive_aquatic.blanked(8, "skin_protection")
    grouped = issues_by_agent(errors(verify(corrosive_aquatic, sds)))
    assert list(grouped) == ["handling_exposure"]
    assert rule_ids(grouped["handling_exposure"]) == {"L2.corrosive.skin_protection"}


def test_the_section_owner_table_matches_the_agents() -> None:
    """Routing to an agent that does not own the section would send feedback nowhere."""
    from sds_agent.agents.base import default_agents

    from_agents = {
        section: agent.name for agent in default_agents() for section in agent.owned_sections
    }
    assert from_agents == SECTION_OWNERS


def test_a_cited_text_and_a_not_determined_are_both_read(irritant: Case) -> None:
    """Both shapes carry text a reader sees, so both are checked for stray H-codes."""
    sds = irritant.tampered(
        13, "disposal_methods", NotDetermined(reason="blocked because H350 applies").model_dump()
    )
    found = check_rule_consistency(sds, irritant.classification)
    assert "L1.prose.h_code_not_classified" in rule_ids(found)
    assert isinstance(sds.section_13.disposal_methods, NotDetermined)
    assert isinstance(irritant.sds.section_4.eye_contact, CitedText)
