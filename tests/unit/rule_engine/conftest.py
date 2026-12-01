"""Hand-written substance fixtures for the rule engine tests.

These are TEST FIXTURES, not reference data. The numbers are realistic so the tests read
sensibly, but nothing here is sourced and nothing here may be used for a real classification.
Real substance data arrives in #8 with a source on every value.
"""

from collections.abc import Sequence

import pytest

from sds_agent.models import (
    AcuteToxicityEstimate,
    Component,
    HazardClass,
    HazardClassification,
    MFactor,
    PhysicalProperties,
    SourceRef,
    SpecificConcentrationLimit,
    SubstanceRecord,
)

FIXTURE_SOURCE = SourceRef(source_type="curated", reference="test fixture, not sourced data")


def classification(hazard_class: HazardClass, category: str, h_code: str) -> HazardClassification:
    """A fixture classification."""
    return HazardClassification(
        hazard_class=hazard_class, category=category, h_code=h_code, source=FIXTURE_SOURCE
    )


def scl(hazard_class: HazardClass, category: str, lower_pct: float) -> SpecificConcentrationLimit:
    """A fixture specific concentration limit."""
    return SpecificConcentrationLimit(
        hazard_class=hazard_class, category=category, lower_pct=lower_pct, source=FIXTURE_SOURCE
    )


def ate(route: str, value: float, unit: str) -> AcuteToxicityEstimate:
    """A fixture acute toxicity estimate."""
    return AcuteToxicityEstimate(
        route=route,  # type: ignore[arg-type]
        value=value,
        unit=unit,
        source=FIXTURE_SOURCE,
    )


def record(
    name: str,
    *,
    resolved: bool = True,
    classifications: Sequence[HazardClassification] = (),
    scls: Sequence[SpecificConcentrationLimit] = (),
    m_factors: Sequence[MFactor] = (),
    ates: Sequence[AcuteToxicityEstimate] = (),
    physical_state: str | None = "liquid",
) -> SubstanceRecord:
    """A fixture substance record."""
    return SubstanceRecord(
        input_name=name,
        resolved=resolved,
        preferred_name=name,
        classifications=list(classifications),
        specific_concentration_limits=list(scls),
        m_factors=list(m_factors),
        acute_toxicity_estimates=list(ates),
        properties=PhysicalProperties(physical_state=physical_state),
    )


def mixture(*pairs: tuple[str, float | None]) -> list[Component]:
    """Build mixture components from (name, concentration) pairs."""
    return [Component(iupac_name=name, concentration_pct=pct) for name, pct in pairs]


@pytest.fixture
def water() -> SubstanceRecord:
    """Resolved, with no classifications: known not to be classified for anything."""
    return record("oxidane")


@pytest.fixture
def unresolved() -> SubstanceRecord:
    """A substance the data layer could not resolve."""
    return record("unobtainium", resolved=False)


@pytest.fixture
def skin_corr_1a() -> SubstanceRecord:
    return record(
        "skin-corr-1a",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1A", "H314")],
    )


@pytest.fixture
def skin_corr_1b() -> SubstanceRecord:
    return record(
        "skin-corr-1b",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314")],
    )


@pytest.fixture
def skin_irrit_2() -> SubstanceRecord:
    return record(
        "skin-irrit-2",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "2", "H315")],
    )


@pytest.fixture
def hydrogen_chloride() -> SubstanceRecord:
    """Hydrogen chloride with its CLP specific concentration limits (fixture values)."""
    return record(
        "chlorane",
        classifications=[
            classification(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314"),
            classification(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "1", "H318"),
            classification(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H335"),
            classification(HazardClass.ACUTE_TOXICITY_INHALATION, "3", "H331"),
        ],
        scls=[
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "1B", 25.0),
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "2", 10.0),
            scl(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "2", 10.0),
        ],
        ates=[ate("inhalation_gas", 2810.0, "ppmV")],
        physical_state="gas",
    )


@pytest.fixture
def carcinogen_1b() -> SubstanceRecord:
    return record(
        "carc-1b",
        classifications=[classification(HazardClass.CARCINOGENICITY, "1B", "H350")],
    )


@pytest.fixture
def reprotoxin_1b() -> SubstanceRecord:
    """Carries a suffixed H-code, as reproductive toxins do."""
    return record(
        "repr-1b",
        classifications=[classification(HazardClass.REPRODUCTIVE_TOXICITY, "1B", "H360FD")],
    )


@pytest.fixture
def aquatic_acute_1_m10() -> SubstanceRecord:
    return record(
        "aquatic-1-m10",
        classifications=[
            classification(HazardClass.AQUATIC_ACUTE, "1", "H400"),
            classification(HazardClass.AQUATIC_CHRONIC, "1", "H410"),
        ],
        m_factors=[
            MFactor(hazard_class=HazardClass.AQUATIC_ACUTE, value=10, source=FIXTURE_SOURCE),
            MFactor(hazard_class=HazardClass.AQUATIC_CHRONIC, value=10, source=FIXTURE_SOURCE),
        ],
    )


@pytest.fixture
def acute_oral_3() -> SubstanceRecord:
    """Category only, no measured ATE: the converted value 100 mg/kg applies."""
    return record(
        "acute-oral-3",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "3", "H301")],
    )


@pytest.fixture
def acute_oral_measured() -> SubstanceRecord:
    """A measured oral ATE of 200 mg/kg."""
    return record(
        "acute-oral-measured",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "3", "H301")],
        ates=[ate("oral", 200.0, "mg/kg")],
    )


@pytest.fixture
def flammable_liquid_2() -> SubstanceRecord:
    return record(
        "flam-2",
        classifications=[classification(HazardClass.FLAMMABLE_LIQUID, "2", "H225")],
    )


@pytest.fixture
def flammable_liquid_3() -> SubstanceRecord:
    return record(
        "flam-3",
        classifications=[classification(HazardClass.FLAMMABLE_LIQUID, "3", "H226")],
    )
