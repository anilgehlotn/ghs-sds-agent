"""The SDS section models: what they accept, what they refuse, and round-tripping."""

import datetime as dt

import pytest
from pydantic import ValidationError

from sds_agent.models import (
    NOT_DETERMINED_TEXT,
    SECTION_MODELS,
    AccidentalRelease,
    CitedText,
    ComplianceReport,
    Composition,
    CompositionEntry,
    Disposal,
    Ecological,
    ExposureControls,
    ExposureLimit,
    FireFighting,
    FirstAid,
    HandlingStorage,
    HazardIdentification,
    Identification,
    LabelElements,
    MixtureClassification,
    NotDetermined,
    OtherInfo,
    PhysicalChemical,
    PropertyValue,
    Regulatory,
    RunManifest,
    SafetyDataSheet,
    SourceRef,
    StabilityReactivity,
    Toxicological,
    Transport,
    VerificationIssue,
)


def source() -> SourceRef:
    """A minimal provenance record."""
    return SourceRef(source_type="curated", reference="test fixture")


def empty_classification() -> MixtureClassification:
    """A classification with no hazards, which is a valid result in itself."""
    return MixtureClassification(
        rule_pack="un-ghs-rev11-clp-aligned",
        hazards=[],
        label=LabelElements(),
        data_gaps=[],
    )


def full_sheet() -> SafetyDataSheet:
    """A complete document, every section present."""
    return SafetyDataSheet(
        section_1=Identification(
            product_identifier=CitedText(text="Mixture of ethanol, water", source_type="user")
        ),
        section_2=HazardIdentification(classification=empty_classification()),
        section_3=Composition(
            components=[
                CompositionEntry(
                    display_name="ethanol",
                    iupac_name="ethanol",
                    cas="64-17-5",
                    concentration_pct=70.0,
                    h_codes=["H226", "H319"],
                    source=source(),
                )
            ]
        ),
        section_4=FirstAid(),
        section_5=FireFighting(),
        section_6=AccidentalRelease(),
        section_7=HandlingStorage(),
        section_8=ExposureControls(
            control_parameters=[
                ExposureLimit(
                    component="ethanol",
                    limit_type="TWA",
                    value=1000.0,
                    unit="ppm",
                    basis="example list",
                    source=source(),
                )
            ]
        ),
        section_9=PhysicalChemical(
            properties=[
                PropertyValue(name="pH", value=7.0, unit="", source=source()),
                PropertyValue(name="Flash point", not_determined_reason="test required"),
            ]
        ),
        section_10=StabilityReactivity(),
        section_11=Toxicological(
            summaries=[CitedText(text="No data", citations=["UN GHS Rev.11 §A4.3.11, p. 421"])],
            acute_toxicity_estimates=["oral ATE 7060 mg/kg"],
        ),
        section_12=Ecological(),
        section_13=Disposal(),
        section_14=Transport(),
        section_15=Regulatory(regulations=[CitedText(text="EU CLP", source_type="clp_annex_vi")]),
        section_16=OtherInfo(
            revision_date=dt.date(2026, 12, 2),
            data_sources=["PubChem"],
            abbreviations=["ATE: acute toxicity estimate"],
            disclaimer="Provided without warranty.",
        ),
        section_status={number: "ok" for number in SECTION_MODELS},
        compliance=ComplianceReport(passed=True, issues=[], summary="no blocking issues"),
        manifest=RunManifest(
            input_sha256="0" * 64,
            substance_snapshot_id="substances.json@abc123",
            rule_pack="un-ghs-rev11-clp-aligned",
            models={"identification_hazards": "stub"},
            prompt_versions={},
            created_at=dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.UTC),
        ),
    )


def test_a_full_sheet_constructs() -> None:
    """Every section is present and the document validates."""
    sheet = full_sheet()
    assert sorted(sheet.section_status) == sorted(SECTION_MODELS)
    assert sheet.compliance.passed is True
    assert sheet.section_3.components[0].cas == "64-17-5"


def test_sections_are_reachable_by_number() -> None:
    """A caller can ask for a section without building the attribute name."""
    sheet = full_sheet()
    for number, model in SECTION_MODELS.items():
        assert isinstance(sheet.section(number), model)
    with pytest.raises(KeyError, match="no SDS section numbered 17"):
        sheet.section(17)


def test_not_determined_carries_its_reason() -> None:
    """An absent value says why, and reads as the SDS wording by default."""
    default = NotDetermined()
    assert default.reason == NOT_DETERMINED_TEXT
    assert NotDetermined(reason="test required").reason == "test required"


def test_a_field_is_either_cited_text_or_not_determined() -> None:
    """Both shapes are accepted, and each keeps its own type through validation."""
    cited = FirstAid(inhalation=CitedText(text="Move to fresh air.", citations=["§A4.3.4"]))
    assert isinstance(cited.inhalation, CitedText)
    assert cited.inhalation.citations == ["§A4.3.4"]
    # Untouched fields default to a stated absence rather than an empty string.
    assert isinstance(cited.eye_contact, NotDetermined)


def test_unknown_fields_are_refused() -> None:
    """extra='forbid' everywhere, so a typo cannot silently become a new field."""
    with pytest.raises(ValidationError):
        FirstAid(inhalaton=CitedText(text="typo"))  # type: ignore[call-arg]


def test_section_14_is_undetermined_by_default() -> None:
    """Transport classification is out of scope, so the section is empty by design."""
    transport = Transport()
    for value in (
        transport.un_number,
        transport.proper_shipping_name,
        transport.transport_hazard_class,
        transport.packing_group,
        transport.environmental_hazards,
    ):
        assert isinstance(value, NotDetermined)


def test_exposure_controls_accepts_limits_or_a_stated_absence() -> None:
    """Section 8 either lists limits or says it has none."""
    assert isinstance(ExposureControls().control_parameters, NotDetermined)
    listed = ExposureControls(
        control_parameters=[ExposureLimit(component="ethanol", limit_type="TWA")]
    )
    assert isinstance(listed.control_parameters, list)


# ------------------------------------------------------------------------------------------
# PropertyValue: the validator that keeps Section 9 honest
# ------------------------------------------------------------------------------------------


def test_a_property_with_a_value_needs_a_source() -> None:
    """A number with nothing behind it is exactly what must not reach Section 9."""
    with pytest.raises(ValidationError, match="has a value but no source"):
        PropertyValue(name="Flash point", value=13.0, unit="°C")


def test_a_property_with_neither_value_nor_reason_is_refused() -> None:
    """An empty property must say why it is empty."""
    with pytest.raises(ValidationError, match="must say why"):
        PropertyValue(name="Flash point")


def test_a_property_cannot_be_both_determined_and_not() -> None:
    """A value and a reason together would leave the reader guessing which is true."""
    with pytest.raises(ValidationError, match="exactly one"):
        PropertyValue(
            name="pH",
            value=1.0,
            source=source(),
            not_determined_reason="test required",
        )


def test_a_property_may_be_text_with_a_source() -> None:
    """Not every property is numeric; 'colourless liquid' is a value too."""
    described = PropertyValue(name="Physical state", text="colourless liquid", source=source())
    assert described.value is None
    assert described.text == "colourless liquid"


def test_a_property_may_be_a_stated_absence() -> None:
    """A reason alone is valid, and needs no source."""
    absent = PropertyValue(name="Flash point", not_determined_reason="test required")
    assert absent.source is None


# ------------------------------------------------------------------------------------------
# Serialisation
# ------------------------------------------------------------------------------------------


def test_a_full_sheet_round_trips_through_json() -> None:
    """The document survives JSON unchanged, which is what the API will send."""
    original = full_sheet()
    restored = SafetyDataSheet.model_validate_json(original.model_dump_json())
    assert restored == original


def test_the_union_survives_the_round_trip() -> None:
    """A CitedText does not come back as a NotDetermined, or the other way round."""
    original = full_sheet()
    restored = SafetyDataSheet.model_validate_json(original.model_dump_json())
    assert isinstance(restored.section_1.product_identifier, CitedText)
    assert isinstance(restored.section_4.inhalation, NotDetermined)
    assert isinstance(restored.section_9.properties[0].value, float)


def test_a_verification_issue_round_trips() -> None:
    """Issues cross the same boundary as the document."""
    issue = VerificationIssue(
        layer="L1",
        section=2,
        field="label.signal_word",
        rule_id="L1.label.signal_word_matches",
        message="signal word does not match the rule engine",
        severity="error",
    )
    assert VerificationIssue.model_validate_json(issue.model_dump_json()) == issue
