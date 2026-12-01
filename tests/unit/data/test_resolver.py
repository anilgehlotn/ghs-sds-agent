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
