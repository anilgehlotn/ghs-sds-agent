"""Read the curated EU CLP Annex VI data file.

The file is produced by ``scripts/build_curated_substances.py`` from the official Annex VI
table. It is the only place specific concentration limits, M-factors and ATEs come from, since
no other reachable source publishes them. When the file is absent, the service says so with a
data gap rather than falling back to generic limits silently.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from sds_agent.data.clp_mapping import (
    UnknownNotationError,
    map_annex_vi_code,
)
from sds_agent.models import (
    AcuteToxicityEstimate,
    DataGap,
    HazardClassification,
    MFactor,
    SourceRef,
    SpecificConcentrationLimit,
)

CURATED_PATH = Path("data/curated/substances.yaml")
SELECTION_PATH = Path("data/curated/annex_vi_selection.yaml")

MINIMUM_CLASSIFICATION_MARKER = "*"
MINIMUM_CLASSIFICATION_NOTE = (
    "Annex VI marks this as a minimum classification (*): the real classification may be more "
    "severe, and testing may be required to confirm it"
)


class CuratedDataError(RuntimeError):
    """The curated file exists but does not parse."""


@lru_cache(maxsize=4)
def load_curated(path: Path | str = CURATED_PATH) -> dict[str, dict[str, Any]]:
    """Load the curated Annex VI entries, keyed by CAS number. Missing file gives ``{}``."""
    file_path = Path(path)
    if not file_path.exists():
        return {}
    data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    substances = data.get("substances")
    if substances is None:
        raise CuratedDataError(f"{file_path}: no 'substances' key")
    if not isinstance(substances, dict):
        raise CuratedDataError(f"{file_path}: 'substances' must be a mapping keyed by CAS")
    return substances


def _source_ref(entry: dict[str, Any]) -> SourceRef:
    """The SourceRef for one curated entry."""
    source = entry.get("source") or {}
    index_number = entry.get("index_number")
    reference_parts = [
        "EU CLP Annex VI",
        f"index {index_number}" if index_number else None,
        source.get("version"),
        f"retrieved {source.get('retrieved_date')}" if source.get("retrieved_date") else None,
    ]
    return SourceRef(
        source_type="clp_annex_vi",
        reference=", ".join(part for part in reference_parts if part),
        url=source.get("url"),
    )


@lru_cache(maxsize=1)
def load_selection(path: Path | str = SELECTION_PATH) -> dict[str, dict[str, Any]]:
    """Load the explicit choice made for each CAS with several Annex VI rows."""
    file_path = Path(path)
    if not file_path.exists():
        return {}
    data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    return data.get("selections") or {}


def curated_entry(cas: str | None, path: Path | str = CURATED_PATH) -> dict[str, Any] | None:
    """The curated entry for a CAS number, if there is one."""
    if cas is None:
        return None
    return load_curated(path).get(cas)


def build_from_curated(
    entry: dict[str, Any], component_name: str
) -> tuple[
    list[HazardClassification],
    list[SpecificConcentrationLimit],
    list[MFactor],
    list[AcuteToxicityEstimate],
    list[DataGap],
    list[str],
]:
    """Turn one curated Annex VI entry into model objects, with its data gaps and notes."""
    from sds_agent.models import HazardClass

    source = _source_ref(entry)
    classifications: list[HazardClassification] = []
    limits: list[SpecificConcentrationLimit] = []
    m_factors: list[MFactor] = []
    estimates: list[AcuteToxicityEstimate] = []
    gaps: list[DataGap] = []
    notes: list[str] = []

    for raw in entry.get("classifications") or []:
        code = raw.get("abbreviation")
        category = raw.get("category")
        h_code = raw.get("h_code")
        combined = f"{code} {category}".strip() if category else str(code)
        try:
            mapped = map_annex_vi_code(combined, h_code)
        except UnknownNotationError as error:
            raise CuratedDataError(f"{component_name}: {error}") from error
        if mapped is None:
            notes.append(f"{combined} is out of scope for this engine")
            continue
        classifications.append(
            HazardClassification(
                hazard_class=mapped.hazard_class,
                category=mapped.category,
                h_code=h_code or mapped.h_code,
                source=source,
            )
        )
        if MINIMUM_CLASSIFICATION_MARKER in str(raw.get("notes") or ""):
            gaps.append(
                DataGap(
                    field="classifications",
                    component=component_name,
                    impact=MINIMUM_CLASSIFICATION_NOTE,
                    recommendation=(
                        "check the substance's registration dossier for a more severe "
                        "classification before relying on this one"
                    ),
                )
            )

    for raw in entry.get("scls") or []:
        try:
            mapped = map_annex_vi_code(
                f"{raw.get('abbreviation')} {raw.get('category')}".strip(), raw.get("h_code")
            )
        except UnknownNotationError as error:
            raise CuratedDataError(f"{component_name}: {error}") from error
        if mapped is None:
            continue
        lower = raw.get("lower_pct")
        if lower is None:
            notes.append(f"SCL without a lower bound skipped: {raw.get('raw_text')!r}")
            continue
        limits.append(
            SpecificConcentrationLimit(
                hazard_class=mapped.hazard_class,
                category=mapped.category,
                lower_pct=float(lower),
                upper_pct=(float(raw["upper_pct"]) if raw.get("upper_pct") is not None else None),
                source=source,
            )
        )

    aquatic = {
        "acute": HazardClass.AQUATIC_ACUTE,
        "chronic": HazardClass.AQUATIC_CHRONIC,
    }
    for kind, value in (entry.get("m_factors") or {}).items():
        hazard_class = aquatic.get(str(kind).lower())
        if hazard_class is None:
            raise CuratedDataError(f"{component_name}: unknown M-factor kind {kind!r}")
        m_factors.append(MFactor(hazard_class=hazard_class, value=int(value), source=source))

    for raw in entry.get("ates") or []:
        estimates.append(
            AcuteToxicityEstimate(
                route=raw["route"],
                value=float(raw["value"]),
                unit=str(raw["unit"]),
                is_converted_from_category=False,
                source=source,
            )
        )

    return classifications, limits, m_factors, estimates, gaps, notes
