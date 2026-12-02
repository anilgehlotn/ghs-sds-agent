"""Construction and validation tests for the shared data models."""

import pytest
from pydantic import ValidationError

from sds_agent.models import (
    AcuteToxicityEstimate,
    Component,
    DataGap,
    Derivation,
    DerivationInput,
    HazardClass,
    HazardClassification,
    LabelElements,
    MeasuredValue,
    MFactor,
    MixtureClassification,
    MixtureHazard,
    MixtureInput,
    PhysicalProperties,
    SourceRef,
    SpecificConcentrationLimit,
    Statement,
    SubstanceRecord,
)

SOURCE = SourceRef(source_type="pubchem", reference="PubChem CID 702", url=None)


def test_source_ref_and_data_gap() -> None:
    """SourceRef and DataGap build from plain values."""
    assert SOURCE.source_type == "pubchem"
    gap = DataGap(
        field="flash_point_c",
        component="ethanol",
        impact="cannot classify flammability",
        recommendation="measure the flash point",
    )
    assert gap.component == "ethanol"


def test_hazard_models_construct() -> None:
    """Hazard classification, SCL, M-factor and ATE build from valid values."""
    classification = HazardClassification(
        hazard_class=HazardClass.SKIN_CORROSION_IRRITATION,
        category="1B",
        h_code="H314",
        source=SOURCE,
    )
    assert classification.hazard_class is HazardClass.SKIN_CORROSION_IRRITATION

    scl = SpecificConcentrationLimit(
        hazard_class=HazardClass.SKIN_CORROSION_IRRITATION,
        category="1B",
        lower_pct=5.0,
        upper_pct=10.0,
        source=SOURCE,
    )
    assert scl.upper_pct == 10.0

    m_factor = MFactor(hazard_class=HazardClass.AQUATIC_ACUTE, value=10, source=SOURCE)
    assert m_factor.value == 10

    ate = AcuteToxicityEstimate(route="oral", value=500.0, unit="mg/kg", source=SOURCE)
    assert ate.is_converted_from_category is False


def test_substance_models_construct() -> None:
    """Component, MeasuredValue, properties and SubstanceRecord build and default."""
    component = Component(iupac_name="  ethanol  ", concentration_pct=40.0)
    assert component.iupac_name == "ethanol"
    assert component.display_name is None

    props = PhysicalProperties(
        physical_state="liquid",
        flash_point_c=MeasuredValue(value=13.0, unit="C", source=SOURCE),
    )
    assert props.ph is None

    record = SubstanceRecord(input_name="ethanol", resolved=True, cid=702)
    assert record.classifications == []
    assert record.m_factors == []
    assert record.data_gaps == []
    assert record.properties == PhysicalProperties()
    assert record.cas is None


def test_classification_models_construct() -> None:
    """Derivation, MixtureHazard and the label build from valid values."""
    hazard = MixtureHazard(
        hazard_class=HazardClass.SKIN_CORROSION_IRRITATION,
        category="1B",
        h_code="H314",
        derivation=Derivation(
            rule_id="skin_corr.additivity",
            inputs=[DerivationInput(component="ethanol", category="1B", concentration_pct=12.0)],
            computation="sum(Cat 1) = 12.0 >= 5.0",
            citation="UN GHS Rev.11 §3.2.3.3",
            margin_pct=7.0,
            margin_unit="percentage_points",
        ),
        confidence="high",
    )
    assert hazard.derivation.inputs[0].value is None

    label = LabelElements(
        pictograms=["GHS05"],
        signal_word="Danger",
        hazard_statements=[Statement(code="H314", text="Causes severe skin burns.")],
    )
    assert label.precautionary_statements == []


def test_mixture_input_valid() -> None:
    """A mixture of distinct components summing under 100% is accepted."""
    mixture = MixtureInput(
        components=[
            Component(iupac_name="ethanol", concentration_pct=40.0),
            Component(iupac_name="water", concentration_pct=60.0),
            Component(iupac_name="denatonium benzoate", concentration_pct=None),
        ]
    )
    assert len(mixture.components) == 3


def test_mixture_input_rejects_sum_over_100() -> None:
    """Known concentrations may not exceed 100%."""
    with pytest.raises(ValidationError, match="exceeds 100"):
        MixtureInput(
            components=[
                Component(iupac_name="ethanol", concentration_pct=60.0),
                Component(iupac_name="water", concentration_pct=60.0),
            ]
        )


def test_mixture_input_allows_tolerance() -> None:
    """A sum within the 0.01 tolerance is accepted."""
    mixture = MixtureInput(
        components=[
            Component(iupac_name="ethanol", concentration_pct=50.005),
            Component(iupac_name="water", concentration_pct=50.005),
        ]
    )
    assert len(mixture.components) == 2


def test_mixture_input_rejects_duplicate_names() -> None:
    """The same IUPAC name may not appear twice, whatever its case."""
    with pytest.raises(ValidationError, match="duplicate component"):
        MixtureInput(
            components=[
                Component(iupac_name="Ethanol", concentration_pct=40.0),
                Component(iupac_name="ethanol", concentration_pct=10.0),
            ]
        )


@pytest.mark.parametrize("h_code", ["H314", "H360FD", "EUH071"])
def test_hazard_classification_accepts_h_codes(h_code: str) -> None:
    """Plain, suffixed and EU hazard codes are accepted."""
    classification = HazardClassification(
        hazard_class=HazardClass.CARCINOGENICITY,
        category="1A",
        h_code=h_code,
        source=SOURCE,
    )
    assert classification.h_code == h_code


def test_hazard_classification_rejects_bad_h_code() -> None:
    """A code that is not a hazard statement is rejected."""
    with pytest.raises(ValidationError):
        HazardClassification(
            hazard_class=HazardClass.CARCINOGENICITY,
            category="1A",
            h_code="X123",
            source=SOURCE,
        )


def test_label_elements_rejects_bad_pictogram() -> None:
    """Pictogram codes outside GHS01-GHS09 are rejected."""
    with pytest.raises(ValidationError):
        LabelElements(pictograms=["GHS10"], signal_word="Danger")


def test_scl_rejects_upper_not_above_lower() -> None:
    """An SCL band must widen upwards."""
    with pytest.raises(ValidationError, match="upper_pct must be greater"):
        SpecificConcentrationLimit(
            hazard_class=HazardClass.SKIN_CORROSION_IRRITATION,
            category="1B",
            lower_pct=5.0,
            upper_pct=5.0,
            source=SOURCE,
        )


def test_m_factor_rejects_non_aquatic_class() -> None:
    """An M-factor only applies to the aquatic hazard classes."""
    with pytest.raises(ValidationError, match="aquatic_acute or aquatic_chronic"):
        MFactor(hazard_class=HazardClass.CARCINOGENICITY, value=10, source=SOURCE)


def test_extra_fields_forbidden() -> None:
    """Unknown fields are rejected rather than silently dropped."""
    with pytest.raises(ValidationError):
        SourceRef(source_type="pubchem", reference="PubChem CID 702", note="extra")


def test_mixture_classification_json_round_trip() -> None:
    """A full classification survives a JSON round trip unchanged."""
    original = MixtureClassification(
        rule_pack="un_ghs_rev11",
        hazards=[
            MixtureHazard(
                hazard_class=HazardClass.AQUATIC_CHRONIC,
                category="2",
                h_code="H411",
                derivation=Derivation(
                    rule_id="aquatic_chronic.summation",
                    inputs=[
                        DerivationInput(
                            component="ethanol",
                            category="2",
                            concentration_pct=12.0,
                            value=10.0,
                            note="M-factor applied",
                        )
                    ],
                    computation="sum(M x C) = 120.0 >= 25.0",
                    citation="UN GHS Rev.11 §4.1.3.5.5",
                    margin_pct=95.0,
                    margin_unit="percent_of_threshold",
                ),
                confidence="medium",
            )
        ],
        label=LabelElements(
            pictograms=["GHS09"],
            signal_word="Warning",
            hazard_statements=[Statement(code="H411", text="Toxic to aquatic life.")],
            precautionary_statements=[Statement(code="P273", text="Avoid release.")],
        ),
        data_gaps=[
            DataGap(
                field="m_factors",
                component="water",
                impact="aquatic summation may be understated",
                recommendation="look up the M-factor",
            )
        ],
    )
    restored = MixtureClassification.model_validate_json(original.model_dump_json())
    assert restored == original
