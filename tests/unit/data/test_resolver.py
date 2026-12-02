"""Identity resolution, against recorded responses only."""

import pytest

from sds_agent.data.resolver import is_valid_cas, resolve_name
from tests.unit.data.conftest import FakeHttpClient


def test_resolves_a_name_pubchem_knows(fake_client: FakeHttpClient) -> None:
    """A name PubChem resolves gives a full identity without touching OPSIN."""
    identity = resolve_name("ethanol", fake_client)
    assert identity.resolved is True
    assert identity.cid == 702
    assert identity.cas == "64-17-5"
    assert identity.inchikey == "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    assert identity.molecular_formula == "C2H6O"
    assert identity.preferred_name == "Ethanol"
    assert identity.data_gaps == []
    assert not any("opsin" in url for url in fake_client.requested)


def test_falls_back_to_opsin(fake_client: FakeHttpClient) -> None:
    """A name PubChem does not know is parsed by OPSIN, then matched by InChIKey."""
    identity = resolve_name("chlorane", fake_client)
    assert identity.resolved is True
    assert identity.cid == 313
    assert identity.inchikey == "VEXZGXHMUGYJMC-UHFFFAOYSA-N"
    assert identity.cas == "7647-01-0"
    assert any("opsin" in url for url in fake_client.requested)
    assert any("parsed by OPSIN" in note for note in identity.notes)


def test_unresolved_name_reports_a_data_gap(fake_client: FakeHttpClient) -> None:
    """A name neither service knows is reported, never guessed."""
    identity = resolve_name("notarealchemicalxyz", fake_client)
    assert identity.resolved is False
    assert identity.cid is None
    assert len(identity.data_gaps) == 1
    assert identity.data_gaps[0].field == "substance_record"
    assert "unknown hazard" in identity.data_gaps[0].impact


def test_cas_is_chosen_by_checksum(fake_client: FakeHttpClient) -> None:
    """The CAS picked from the synonym list passes its own check digit."""
    identity = resolve_name("ethanol", fake_client)
    assert identity.cas is not None
    assert is_valid_cas(identity.cas)


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        ("64-17-5", True),
        ("7647-01-0", True),
        ("7732-18-5", True),
        ("50-00-0", True),
        ("64-17-6", False),
        ("7647-01-1", False),
        ("not-a-cas", False),
        ("1-2-3", False),
    ],
)
def test_cas_checksum(value: str, valid: bool) -> None:
    """The CAS check digit is the weighted sum of the preceding digits, modulo 10."""
    assert is_valid_cas(value) is valid


def test_cas_gap_when_no_valid_synonym(fake_client: FakeHttpClient) -> None:
    """A compound whose synonyms carry no valid CAS is reported as a gap."""
    from sds_agent.data.resolver import PUBCHEM_BASE

    fake_client.responses[f"{PUBCHEM_BASE}/compound/cid/702/synonyms/JSON"] = {
        "InformationList": {"Information": [{"CID": 702, "Synonym": ["ethyl alcohol"]}]}
    }
    identity = resolve_name("ethanol", fake_client)
    assert identity.cas is None
    assert any(gap.field == "cas" for gap in identity.data_gaps)


# --------------------------------------------------------------------------------------
# PubChem's substance namespace, for substances that are not single compounds
# --------------------------------------------------------------------------------------

SUBSTANCE_CIDS_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/substance/name/{name}/cids/JSON"
PROPERTIES_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/"
    "MolecularFormula,ConnectivitySMILES,SMILES,InChIKey,Title/JSON"
)
SYNONYMS_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"


def xylene_responses(cids: list[int]) -> dict[str, object]:
    """Recorded responses for a name that only the substance namespace knows.

    Shaped after the real replies: PubChem has no compound record for "dimethylbenzene", OPSIN
    cannot parse it without locants, and the substance namespace links it to compounds whose
    synonyms carry an isomer's CAS rather than the mixture's.
    """
    return {
        SUBSTANCE_CIDS_URL.format(name="dimethylbenzene"): {
            "InformationList": {
                "Information": [{"SID": 17389685, "CID": cids}],
            }
        },
        PROPERTIES_URL.format(cid=cids[0]): {
            "PropertyTable": {
                "Properties": [
                    {
                        "CID": cids[0],
                        "MolecularFormula": "C8H10",
                        "ConnectivitySMILES": "CC1=CC(=CC=C1)C",
                        "InChIKey": "IVSZLXZYQVIEFR-UHFFFAOYSA-N",
                        "Title": "M-Xylene",
                    }
                ]
            }
        },
        SYNONYMS_URL.format(cid=cids[0]): {
            "InformationList": {
                "Information": [{"CID": cids[0], "Synonym": ["M-XYLENE", "108-38-3"]}]
            }
        },
    }


def test_the_substance_namespace_resolves_what_the_compound_namespace_cannot() -> None:
    """A mixture of isomers has no compound record, so the compound lookup must not be the end.

    Xylene is three isomers in unspecified proportions; PubChem indexes it as a substance.
    """
    client = FakeHttpClient(xylene_responses([7929]))
    identity = resolve_name("dimethylbenzene", client)

    assert identity.resolved is True
    assert identity.cid == 7929
    assert identity.cas == "108-38-3"
    assert identity.resolution_path == "pubchem_substance_name"
    assert "substance" in identity.provenance_note
    # The cheaper paths were tried first.
    assert any("compound/name/dimethylbenzene" in url for url in client.requested)
    assert any("opsin" in url for url in client.requested)


def test_an_ambiguous_substance_name_records_the_alternatives() -> None:
    """A name mapping to several compounds is resolved, and the ambiguity is reported.

    Which isomer was chosen decides the CAS number, so a reader has to be told rather than
    left to discover it.
    """
    client = FakeHttpClient(xylene_responses([7929, 7237, 6850715]))
    identity = resolve_name("dimethylbenzene", client)

    assert identity.resolved is True
    assert identity.cid == 7929
    gaps = [gap for gap in identity.data_gaps if gap.field == "cid"]
    assert len(gaps) == 1
    assert "3 PubChem compounds" in gaps[0].impact
    assert "7237" in gaps[0].impact
    assert "supply the CAS number" in gaps[0].recommendation


def test_a_single_substance_match_reports_no_ambiguity() -> None:
    """One candidate is not a choice, so nothing is flagged."""
    identity = resolve_name("dimethylbenzene", FakeHttpClient(xylene_responses([7929])))
    assert [gap.field for gap in identity.data_gaps] == []


def test_a_cas_number_can_be_given_instead_of_a_name() -> None:
    """A caller holding a CAS and no usable name can resolve from it."""
    responses = {
        SUBSTANCE_CIDS_URL.format(name="1330-20-7"): {
            "InformationList": {"Information": [{"SID": 17389685, "CID": [7237]}]}
        },
        PROPERTIES_URL.format(cid=7237): {
            "PropertyTable": {
                "Properties": [
                    {
                        "CID": 7237,
                        "MolecularFormula": "C8H10",
                        "ConnectivitySMILES": "CC1=CC=CC=C1C",
                        "InChIKey": "CTQNGGLPUBDAKN-UHFFFAOYSA-N",
                        "Title": "O-Xylene",
                    }
                ]
            }
        },
    }
    identity = resolve_name("1330-20-7", FakeHttpClient(responses))

    assert identity.resolved is True
    assert identity.cid == 7237
    assert identity.resolution_path == "pubchem_cas_input"
    assert identity.cas == "1330-20-7", "the supplied CAS is authoritative"


def test_a_supplied_cas_is_not_replaced_by_the_compound_s_own() -> None:
    """PubChem standardizes a mixture's substance record to one constituent compound.

    CAS 1330-20-7 (xylene, mixed isomers) standardizes to o-xylene, whose synonyms give
    95-47-6. Reading the CAS back from those synonyms would silently answer a different
    question from the one asked.
    """
    responses = {
        SUBSTANCE_CIDS_URL.format(name="1330-20-7"): {
            "InformationList": {"Information": [{"SID": 1, "CID": [7237]}]}
        },
        PROPERTIES_URL.format(cid=7237): {
            "PropertyTable": {"Properties": [{"CID": 7237, "Title": "O-Xylene"}]}
        },
        SYNONYMS_URL.format(cid=7237): {
            "InformationList": {"Information": [{"CID": 7237, "Synonym": ["O-XYLENE", "95-47-6"]}]}
        },
    }
    client = FakeHttpClient(responses)
    identity = resolve_name("1330-20-7", client)

    assert identity.cas == "1330-20-7"
    assert not any("synonyms" in url for url in client.requested), (
        "the synonym lookup is unnecessary once the CAS is known"
    )


def test_an_invalid_cas_is_treated_as_a_name() -> None:
    """A string that merely looks like a CAS must not take the CAS path."""
    client = FakeHttpClient()
    identity = resolve_name("1330-20-8", client)
    assert identity.resolved is False
    assert not any("substance/name/1330-20-8/cids" in url for url in client.requested[:1])


def test_every_path_failing_still_reports_a_data_gap() -> None:
    """The substance namespace is one more thing to try, not a reason to guess."""
    client = FakeHttpClient()
    identity = resolve_name("notarealchemicalxyz", client)

    assert identity.resolved is False
    assert identity.resolution_path == ""
    assert identity.provenance_note == ""
    assert [gap.field for gap in identity.data_gaps] == ["substance_record"]
    assert any("substance/name/notarealchemicalxyz" in url for url in client.requested)
