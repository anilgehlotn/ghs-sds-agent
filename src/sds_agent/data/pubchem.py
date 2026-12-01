"""Hazard classifications from PubChem PUG-View, with the source of each kept.

PubChem relays two things this project uses, both attributed on the record:

* the EU harmonised classification, cited to *Regulation (EC) No 1272/2008* (CLP Annex VI),
  which is the authoritative classification where it exists;
* the aggregated ECHA C&L Inventory notifications, which carry the share of notifiers
  reporting each H-code. Only codes at or above a threshold share are kept.

Nothing is read from memory: every classification returned here was parsed out of the
PUG-View response, and its ``SourceRef`` says which of the two above it came from.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from sds_agent.data.clp_mapping import UnknownNotationError, map_h_code
from sds_agent.data.http import CachedHttpClient
from sds_agent.models import HazardClassification, SourceRef

PUG_VIEW_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
    "?heading=GHS+Classification"
)
PUBCHEM_COMPOUND_URL = "https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"

HARMONISED_SOURCE_PREFIX = "Regulation (EC) No 1272/2008"
ECHA_SOURCE_NAME = "European Chemicals Agency (ECHA)"
NOTIFIER_THRESHOLD_PCT = 50.0
"""Keep a notified H-code only when at least this share of notifiers reported it."""

NOT_CLASSIFIED_MARKERS = (
    "does not meet ghs hazard criteria",
    "not meeting ghs hazard criteria",
)

H_STATEMENT_RE = re.compile(
    r"^(?P<code>(?:EU)?H\d{3}[A-Za-z]{0,3})\s*(?:\((?P<pct>\d+(?:\.\d+)?)%\))?\s*:"
)


@dataclass
class PubChemClassifications:
    """What PubChem had to say about one compound."""

    classifications: list[HazardClassification] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    explicitly_not_classified: bool = False
    source_used: str | None = None


def _find_section(node: dict[str, Any], heading: str) -> dict[str, Any] | None:
    """Depth-first search for a PUG-View section by its heading."""
    for section in node.get("Section", []) or []:
        if section.get("TOCHeading") == heading:
            return section
        found = _find_section(section, heading)
        if found is not None:
            return found
    return None


def _strings(information: dict[str, Any]) -> list[str]:
    value = information.get("Value", {})
    return [
        item.get("String", "")
        for item in value.get("StringWithMarkup", []) or []
        if isinstance(item, dict)
    ]


def _reference_names(record: dict[str, Any]) -> dict[int, str]:
    return {
        int(reference["ReferenceNumber"]): str(reference.get("SourceName", ""))
        for reference in record.get("Reference", []) or []
        if "ReferenceNumber" in reference
    }


def parse_ghs_classification(payload: dict[str, Any]) -> PubChemClassifications:
    """Parse a PUG-View GHS Classification response.

    The harmonised CLP entry wins when PubChem carries one. Otherwise the aggregated ECHA
    notifications are used, keeping codes at or above the notifier threshold.
    """
    result = PubChemClassifications()
    record = payload.get("Record", {})
    section = _find_section(record, "GHS Classification")
    if section is None:
        result.notes.append("PubChem has no GHS Classification section for this compound")
        return result

    names = _reference_names(record)
    by_source: dict[int, list[dict[str, Any]]] = {}
    for information in section.get("Information", []) or []:
        reference_number = information.get("ReferenceNumber")
        if reference_number is None:
            continue
        by_source.setdefault(int(reference_number), []).append(information)

    saw_not_classified_marker = any(
        any(marker in text.lower() for marker in NOT_CLASSIFIED_MARKERS)
        for items in by_source.values()
        for information in items
        for text in _strings(information)
    )

    harmonised = [
        number
        for number, name in names.items()
        if name.startswith(HARMONISED_SOURCE_PREFIX) and number in by_source
    ]
    echa = [
        number for number, name in names.items() if name == ECHA_SOURCE_NAME and number in by_source
    ]

    chosen: int | None = None
    source_type: str = "pubchem"
    if harmonised:
        chosen = harmonised[0]
        source_type = "clp_annex_vi"
        result.source_used = "clp_harmonised"
    elif echa:
        chosen = echa[0]
        result.source_used = "echa_notifications"
    if chosen is None:
        result.notes.append(
            "PubChem has no harmonised CLP entry and no ECHA C&L notification summary"
        )
        return result

    source_name = names[chosen]
    for information in by_source[chosen]:
        if information.get("Name") != "GHS Hazard Statements":
            continue
        for text in _strings(information):
            match = H_STATEMENT_RE.match(text.strip())
            if match is None:
                continue
            code = match.group("code")
            percentage = float(match.group("pct")) if match.group("pct") else None
            if percentage is not None and percentage < NOTIFIER_THRESHOLD_PCT:
                continue

            try:
                mapped = map_h_code(code)
            except UnknownNotationError as error:
                result.notes.append(f"{code} skipped: {error}")
                continue
            if mapped is None:
                continue

            reference = source_name
            if percentage is not None:
                reference = f"{source_name}, notified by {percentage:g}% of notifiers"
            if mapped.note:
                result.notes.append(f"{code}: {mapped.note}")
            result.classifications.append(
                HazardClassification(
                    hazard_class=mapped.hazard_class,
                    category=mapped.category,
                    h_code=code,
                    source=SourceRef(
                        source_type=source_type,  # type: ignore[arg-type]
                        reference=f"{reference} (via PubChem PUG-View)",
                        url=None,
                    ),
                )
            )

    # The marker only means "not classified" when nothing was classified. PubChem also prints
    # it when a small minority of notifiers reported no hazard, which is not the same thing.
    result.explicitly_not_classified = saw_not_classified_marker and not result.classifications
    return result


def fetch_classifications(cid: int, client: CachedHttpClient) -> PubChemClassifications:
    """Fetch and parse one compound's GHS classification from PubChem."""
    payload = client.get_json(PUG_VIEW_URL.format(cid=cid))
    if payload is None:
        result = PubChemClassifications()
        result.notes.append(f"PubChem has no GHS Classification record for CID {cid}")
        return result
    parsed = parse_ghs_classification(payload)
    url = PUBCHEM_COMPOUND_URL.format(cid=cid)
    parsed.classifications = [
        classification.model_copy(
            update={"source": classification.source.model_copy(update={"url": url})}
        )
        for classification in parsed.classifications
    ]
    return parsed
