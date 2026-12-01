"""Resolve a chemical name to an identity: CID, CAS, InChIKey, SMILES, formula.

PubChem is tried first by name. A name PubChem does not know is parsed by OPSIN, which turns
IUPAC nomenclature into a structure, and the resulting InChIKey is looked up in PubChem. A name
neither service resolves comes back unresolved, with a data gap, and is never guessed at.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from sds_agent.data.http import CachedHttpClient
from sds_agent.models import DataGap

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
OPSIN_BASE = "https://www.ebi.ac.uk/opsin/ws"
IDENTITY_PROPERTIES = "MolecularFormula,ConnectivitySMILES,SMILES,InChIKey,Title"

CAS_PATTERN = re.compile(r"^(\d{2,7})-(\d{2})-(\d)$")


def is_valid_cas(value: str) -> bool:
    """Check a CAS number's trailing check digit.

    The check digit is the sum of each preceding digit times its position from the right,
    modulo 10.
    """
    match = CAS_PATTERN.match(value.strip())
    if match is None:
        return False
    digits = f"{match.group(1)}{match.group(2)}"
    checksum = sum(int(digit) * (index + 1) for index, digit in enumerate(reversed(digits)))
    return checksum % 10 == int(match.group(3))


@dataclass
class Identity:
    """What the resolver could establish about one name."""

    input_name: str
    resolved: bool = False
    cid: int | None = None
    cas: str | None = None
    inchikey: str | None = None
    smiles: str | None = None
    molecular_formula: str | None = None
    preferred_name: str | None = None
    data_gaps: list[DataGap] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _properties_url(path: str) -> str:
    return f"{PUBCHEM_BASE}/compound/{path}/property/{IDENTITY_PROPERTIES}/JSON"


def _first_property(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    properties = payload.get("PropertyTable", {}).get("Properties") or []
    return properties[0] if properties else None


def _pick_cas(synonyms: list[str]) -> str | None:
    """The first synonym that looks like a CAS number and passes its checksum."""
    candidates = [s.strip() for s in synonyms if CAS_PATTERN.match(s.strip())]
    for candidate in candidates:
        if is_valid_cas(candidate):
            return candidate
    return None


def fetch_synonyms(client: CachedHttpClient, cid: int) -> list[str]:
    """Every synonym PubChem lists for a CID, in PubChem's own order."""
    payload = client.get_json(f"{PUBCHEM_BASE}/compound/cid/{cid}/synonyms/JSON")
    if payload is None:
        return []
    information = payload.get("InformationList", {}).get("Information") or []
    if not information:
        return []
    return list(information[0].get("Synonym") or [])


def _apply_properties(identity: Identity, properties: dict[str, Any]) -> None:
    identity.resolved = True
    identity.cid = int(properties["CID"])
    identity.inchikey = properties.get("InChIKey")
    identity.smiles = properties.get("ConnectivitySMILES") or properties.get("SMILES")
    identity.molecular_formula = properties.get("MolecularFormula")
    identity.preferred_name = properties.get("Title")


def resolve_name(name: str, client: CachedHttpClient) -> Identity:
    """Resolve one name to an identity, via PubChem and then OPSIN."""
    identity = Identity(input_name=name)

    properties = _first_property(client.get_json(_properties_url(f"name/{name}")))
    if properties is not None:
        _apply_properties(identity, properties)
    else:
        opsin = client.get_json(f"{OPSIN_BASE}/{name}.json")
        inchikey = (opsin or {}).get("stdinchikey")
        if opsin is not None and opsin.get("status") == "SUCCESS" and inchikey:
            identity.notes.append("PubChem did not know the name; parsed by OPSIN")
            identity.inchikey = inchikey
            identity.smiles = opsin.get("smiles")
            by_key = _first_property(client.get_json(_properties_url(f"inchikey/{inchikey}")))
            if by_key is not None:
                _apply_properties(identity, by_key)
                identity.notes.append("matched in PubChem by the OPSIN InChIKey")

    if not identity.resolved:
        identity.data_gaps.append(
            DataGap(
                field="substance_record",
                component=name,
                impact=(
                    "the substance could not be identified, so it has no hazard data and is "
                    "treated as being of unknown hazard"
                ),
                recommendation=(
                    "check the spelling of the IUPAC name, or add the substance to the curated "
                    "data file with its CAS number and sources"
                ),
            )
        )
        return identity

    if identity.cid is not None:
        synonyms = fetch_synonyms(client, identity.cid)
        identity.cas = _pick_cas(synonyms)
        if identity.cas is None:
            identity.data_gaps.append(
                DataGap(
                    field="cas",
                    component=name,
                    impact=(
                        "without a CAS number the substance cannot be matched against the "
                        "harmonised CLP Annex VI entries"
                    ),
                    recommendation="supply the CAS number in the curated data file",
                )
            )
    return identity
