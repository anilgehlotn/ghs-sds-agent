"""Resolve a chemical name to an identity: CID, CAS, InChIKey, SMILES, formula.

Four paths are tried in order, and the one that worked is recorded on the identity so the
provenance of a record says how its subject was identified:

1. **A CAS number given as the input** is looked up directly. Callers sometimes hold a CAS and
   no usable name, and a CAS is less ambiguous than any name.
2. **PubChem's compound namespace, by name.** The normal path.
3. **OPSIN**, which turns IUPAC nomenclature into a structure, with the resulting InChIKey
   looked up in PubChem. This is what resolves a systematic name PubChem does not index.
4. **PubChem's substance namespace, by name.** A substance that is a *mixture* has no compound
   record at all — xylene, CAS 1330-20-7, is three isomers in unspecified proportions, so
   PubChem's compound namespace does not know the name "xylene" and OPSIN cannot parse
   "dimethylbenzene" without locants. The substance namespace does carry it, and links to a
   standardized CID. Technical mixtures of isomers appear throughout real SDSs, so this is a
   recurring case rather than one awkward substance.

A name none of the four resolves comes back unresolved, with a data gap, and is never guessed
at.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from sds_agent.data.http import CachedHttpClient
from sds_agent.models import DataGap

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
COMPOUND_NAME_PATH = "pubchem_compound_name"
OPSIN_PATH = "opsin_inchikey"
SUBSTANCE_NAME_PATH = "pubchem_substance_name"
CAS_INPUT_PATH = "pubchem_cas_input"

PATH_DESCRIPTIONS: dict[str, str] = {
    COMPOUND_NAME_PATH: "identified by PubChem compound name lookup",
    OPSIN_PATH: "name parsed by OPSIN, then matched in PubChem by InChIKey",
    SUBSTANCE_NAME_PATH: (
        "no PubChem compound record for this name; identified through PubChem's substance "
        "namespace, which carries mixtures of isomers"
    ),
    CAS_INPUT_PATH: "input was a CAS number, identified through PubChem's substance namespace",
}
"""How each resolution path reads in a provenance reference."""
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
    resolution_path: str = ""
    """Which of the four paths identified the substance; empty when none did."""

    data_gaps: list[DataGap] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def provenance_note(self) -> str:
        """How this substance was identified, for a SourceRef reference."""
        return PATH_DESCRIPTIONS.get(self.resolution_path, "")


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


def substance_cids(client: CachedHttpClient, name: str) -> list[int]:
    """Every standardized CID that PubChem's substance namespace links one name to.

    A substance record exists for things that are not single compounds, which is why this
    finds a mixture of isomers that the compound namespace cannot. Several are returned
    because the caller needs to know when a name is ambiguous.
    """
    payload = client.get_json(f"{PUBCHEM_BASE}/substance/name/{name}/cids/JSON")
    if payload is None:
        return []
    found: list[int] = []
    for entry in payload.get("InformationList", {}).get("Information") or []:
        for cid in entry.get("CID") or []:
            if cid and int(cid) not in found:
                found.append(int(cid))
    return found


def _try_substance_namespace(identity: Identity, client: CachedHttpClient, path: str) -> bool:
    """Resolve through the substance namespace, returning whether it worked.

    Where the name maps to several compounds the first is taken and the alternatives are
    recorded as a data gap. A name that denotes a mixture of isomers is ambiguous by nature,
    and a reader of the record needs to see that rather than discover it later.
    """
    candidates = substance_cids(client, identity.input_name)
    if not candidates:
        return False
    properties = _first_property(client.get_json(_properties_url(f"cid/{candidates[0]}")))
    if properties is None:
        return False
    _apply_properties(identity, properties)
    identity.resolution_path = path
    identity.notes.append(PATH_DESCRIPTIONS[path])
    if len(candidates) > 1:
        identity.data_gaps.append(
            DataGap(
                field="cid",
                component=identity.input_name,
                impact=(
                    f"the name maps to {len(candidates)} PubChem compounds "
                    f"({', '.join(str(cid) for cid in candidates[:5])}); CID "
                    f"{candidates[0]} was used, and a different isomer would carry a "
                    "different CAS number"
                ),
                recommendation=(
                    "supply the CAS number instead of the name, or name the specific isomer, "
                    "if which one matters for this mixture"
                ),
            )
        )
    return True


def resolve_name(name: str, client: CachedHttpClient) -> Identity:
    """Resolve one name, or a CAS number, to an identity."""
    identity = Identity(input_name=name)

    if is_valid_cas(name):
        if _try_substance_namespace(identity, client, CAS_INPUT_PATH):
            # The caller supplied the CAS, so it is authoritative. PubChem standardizes a
            # mixture's substance record to one of its constituent compounds — CAS 1330-20-7
            # (xylene, mixed isomers) standardizes to o-xylene — so a CAS read back from the
            # compound's synonyms would silently replace the one that was asked about.
            identity.cas = name.strip()

    if not identity.resolved:
        properties = _first_property(client.get_json(_properties_url(f"name/{name}")))
        if properties is not None:
            _apply_properties(identity, properties)
            identity.resolution_path = COMPOUND_NAME_PATH

    if not identity.resolved:
        opsin = client.get_json(f"{OPSIN_BASE}/{name}.json")
        inchikey = (opsin or {}).get("stdinchikey")
        if opsin is not None and opsin.get("status") == "SUCCESS" and inchikey:
            identity.notes.append("PubChem did not know the name; parsed by OPSIN")
            identity.inchikey = inchikey
            identity.smiles = opsin.get("smiles")
            by_key = _first_property(client.get_json(_properties_url(f"inchikey/{inchikey}")))
            if by_key is not None:
                _apply_properties(identity, by_key)
                identity.resolution_path = OPSIN_PATH
                identity.notes.append("matched in PubChem by the OPSIN InChIKey")

    if not identity.resolved:
        _try_substance_namespace(identity, client, SUBSTANCE_NAME_PATH)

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

    if identity.cid is not None and identity.cas is None:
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
