"""Assemble a :class:`~sds_agent.models.SubstanceRecord` for one name.

Source priority, highest first:

1. **Curated EU CLP Annex VI** (``data/curated/substances.yaml``, ``source_type`` =
   ``clp_annex_vi``). The only source of specific concentration limits, M-factors and ATEs,
   because no other reachable source publishes that column.
2. **PubChem's relay of the harmonised CLP entry**, cited to Regulation (EC) No 1272/2008
   (``source_type`` = ``clp_annex_vi``, with "via PubChem PUG-View" in the reference). Gives
   the harmonised classifications but not the limits column.
3. **PubChem's aggregated ECHA C&L notifications** (``source_type`` = ``pubchem``), keeping
   H-codes reported by at least half the notifiers, with the share recorded in the reference.

A substance with no classification from any of these is recorded as resolved with no
classifications — "known not classified", which is what the rule engine needs for water. A
substance that cannot be identified at all comes back ``resolved=False`` with a data gap.
Physical properties are out of scope here and stay ``None``.
"""

from pathlib import Path

from sds_agent.data.curated import (
    CURATED_PATH,
    build_from_curated,
    curated_entry,
)
from sds_agent.data.http import CachedHttpClient
from sds_agent.data.pubchem import fetch_classifications
from sds_agent.data.resolver import COMPOUND_NAME_PATH, Identity, resolve_name
from sds_agent.models import (
    DataGap,
    HazardClassification,
    PhysicalProperties,
    SubstanceRecord,
)

LIMITS_UNAVAILABLE_NOTE = (
    "no curated EU CLP Annex VI entry for this substance, so any specific concentration "
    "limits, M-factors or ATEs it has are missing and the generic limits will be used"
)


def _note_resolution_path(
    classifications: list[HazardClassification], identity: Identity
) -> list[HazardClassification]:
    """Record in each SourceRef how the substance this data belongs to was identified.

    Only when the identification took an unusual route. A record whose subject was found
    through PubChem's substance namespace, or from a CAS number given instead of a name, is
    attached to a different kind of identity claim than one found by compound name, and a
    reviewer checking the provenance of a classification needs to see which.
    """
    note = identity.provenance_note
    if not note or identity.resolution_path == COMPOUND_NAME_PATH:
        return classifications
    return [
        item.model_copy(
            update={
                "source": item.source.model_copy(
                    update={"reference": f"{item.source.reference} ({note})"}
                )
            }
        )
        for item in classifications
    ]


def _identity_record(identity: Identity) -> SubstanceRecord:
    """An unresolved or bare record carrying whatever identity was established."""
    return SubstanceRecord(
        input_name=identity.input_name,
        resolved=identity.resolved,
        cid=identity.cid,
        cas=identity.cas,
        inchikey=identity.inchikey,
        smiles=identity.smiles,
        molecular_formula=identity.molecular_formula,
        preferred_name=identity.preferred_name,
        properties=PhysicalProperties(),
        data_gaps=list(identity.data_gaps),
    )


def get_substance(
    iupac_name: str,
    client: CachedHttpClient,
    *,
    curated_path: Path | str = CURATED_PATH,
) -> SubstanceRecord:
    """Resolve a name and attach its hazard data from the highest-priority source available."""
    identity = resolve_name(iupac_name, client)
    record = _identity_record(identity)
    if not identity.resolved:
        return record

    display_name = identity.preferred_name or iupac_name
    entry = curated_entry(identity.cas, curated_path)
    if entry is not None:
        classifications, limits, m_factors, estimates, gaps, _notes = build_from_curated(
            entry, display_name
        )
        return record.model_copy(
            update={
                "classifications": _note_resolution_path(classifications, identity),
                "specific_concentration_limits": limits,
                "m_factors": m_factors,
                "acute_toxicity_estimates": estimates,
                "data_gaps": [*record.data_gaps, *gaps],
            }
        )

    parsed = fetch_classifications(identity.cid, client) if identity.cid else None
    classifications = list(parsed.classifications) if parsed else []
    gaps: list[DataGap] = []

    if classifications:
        gaps.append(
            DataGap(
                field="specific_concentration_limits",
                component=display_name,
                impact=LIMITS_UNAVAILABLE_NOTE,
                recommendation=(
                    "add the substance's Annex VI row to data/curated/substances.yaml with "
                    "its specific concentration limits, M-factors and ATEs"
                ),
            )
        )

    return record.model_copy(
        update={
            "classifications": _note_resolution_path(classifications, identity),
            "data_gaps": [*record.data_gaps, *gaps],
        }
    )
