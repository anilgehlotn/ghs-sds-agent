"""#44: a component the data layer cannot identify must not pass as a clean document.

The failure this guards against is the worst one this system can produce. An unidentified
component contributes nothing to any classification rule, so a mixture of 11.5 % hydrogen
chloride and water came out with no hazards, no signal word and no pictogram — and L5
approved it. A document that says nothing about a corrosive acid is not an incomplete
document, it is a wrong one, because the absence of a hazard reads as the absence of danger.

"hydrogen chloride" is the real trigger rather than a contrived one: it is the name on the
supplier's SDS and the display name in ``eval/mixtures/m3``, while the name the resolver knows
is the systematic "chlorane". Supplying the obvious name is the mistake a user makes first.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from sds_agent.graph import final_state
from sds_agent.models import Component, MixtureInput, SubstanceRecord
from sds_agent.render import dumps, from_state, sds_markdown

UNIDENTIFIED = "hydrogen chloride"
"""The name on the supplier's SDS. The resolver knows the systematic name instead."""

IDENTIFIED = "chlorane"
"""The systematic name the committed snapshot carries."""

MIXTURE_DIR = Path("eval/mixtures")


def acid_mixture(name: str) -> MixtureInput:
    """Hydrochloric acid 10 %, with the main component named one way or the other."""
    return MixtureInput(
        components=[
            Component(iupac_name=name, concentration_pct=11.5),
            Component(iupac_name="oxidane", concentration_pct=88.5, display_name="water"),
        ]
    )


def run_for(name: str) -> Any:
    """The finished state for the acid mixture under one spelling."""
    return final_state(acid_mixture(name))


@pytest.fixture(scope="module")
def unidentified_run() -> Any:
    """The run that names the component the way the resolver does not know."""
    return run_for(UNIDENTIFIED)


@pytest.fixture(scope="module")
def identified_run() -> Any:
    """The same mixture under the name the snapshot carries."""
    return run_for(IDENTIFIED)


# ==========================================================================================
# The check
# ==========================================================================================


def test_an_unidentified_component_gives_needs_review(unidentified_run: Any) -> None:
    """The regression test for #44. Before the fix this document was approved."""
    report = unidentified_run.final_compliance
    assert report.status == "needs_review"
    assert report.failed_check_ids == ["L5.components.all_identified"]
    assert report.deterministic_passed is False


def test_the_reason_names_the_component_and_how_to_fix_it(unidentified_run: Any) -> None:
    """A reason a reader can act on, not just a verdict."""
    detail = unidentified_run.final_compliance.check("L5.components.all_identified").detail
    assert repr(UNIDENTIFIED) in detail
    assert "CAS number" in detail
    assert "IUPAC name the resolver knows" in detail
    assert "curated data file" in detail
    assert any(UNIDENTIFIED in reason for reason in unidentified_run.final_compliance.reasons)


def test_the_report_lists_the_unidentified_component(unidentified_run: Any) -> None:
    """Named on the report itself, so every output can show it without re-deriving it."""
    assert unidentified_run.final_compliance.unidentified_components == [UNIDENTIFIED]


def test_the_document_really_has_no_hazards(unidentified_run: Any) -> None:
    """The premise of the check, asserted rather than assumed.

    If the engine ever started classifying an unresolved component, this test would fail and
    the check would need rethinking rather than quietly guarding nothing.
    """
    classification = unidentified_run.classification
    assert classification.hazards == []
    assert classification.label.signal_word is None
    assert classification.label.pictograms == []


def test_the_rule_engine_still_records_its_own_data_gap(unidentified_run: Any) -> None:
    """The gap was always recorded; what was missing was anything that read it."""
    gaps = unidentified_run.final_compliance.data_gaps
    assert any(gap.field == "substance_record" and gap.component == UNIDENTIFIED for gap in gaps)


def test_the_identified_name_is_unaffected(identified_run: Any) -> None:
    """The same mixture under the name the resolver knows classifies and passes as before."""
    report = identified_run.final_compliance
    assert report.unidentified_components == []
    assert report.check("L5.components.all_identified").passed is True
    assert report.failed_check_ids == []
    assert report.status == "approved"
    assert [h.h_code for h in identified_run.classification.hazards] == ["H315", "H319", "H335"]


@pytest.mark.parametrize("path", sorted(MIXTURE_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_the_eval_mixtures_keep_their_status(path: Path) -> None:
    """Every evaluation mixture names components the resolver knows, so none is affected."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    mixture = MixtureInput(
        components=[Component(**component) for component in payload["components"]]
    )
    report = final_state(mixture).final_compliance

    assert report.unidentified_components == []
    assert report.failed_check_ids == []
    assert report.status == "approved"


# ==========================================================================================
# The three outputs
# ==========================================================================================


def test_the_markdown_banner_names_the_component(unidentified_run: Any) -> None:
    """A reader must see it before they see the empty hazard table."""
    run = from_state(unidentified_run, "unidentified")
    text = sds_markdown(run)
    banner = text[: text.index("**This run**")]

    assert "**Status: NEEDS REVIEW**" in banner
    assert f"**Unidentified component(s): {UNIDENTIFIED}.**" in banner
    assert "contributed nothing to the classification in Section 2" in banner
    assert "Treat the hazards shown as incomplete." in banner


def test_the_json_lists_them_at_the_top_level(unidentified_run: Any) -> None:
    """Beside the status, so a consumer need not parse the reasons to find them."""
    payload = json.loads(dumps(from_state(unidentified_run, "unidentified")))
    assert payload["unidentified_components"] == [UNIDENTIFIED]
    assert payload["status"] == "needs_review"


def test_the_json_key_is_empty_rather_than_absent(identified_run: Any) -> None:
    """Always present, so a consumer can read it without checking whether it exists."""
    payload = json.loads(dumps(from_state(identified_run, "identified")))
    assert payload["unidentified_components"] == []


def test_the_cli_line_names_them(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    """``unidentified: <names>`` on the line a user actually reads."""
    from sds_agent import cli

    monkeypatch.setattr(cli, "load_mixture", lambda path: acid_mixture(UNIDENTIFIED))
    written = (MIXTURE_DIR / "m3_hydrochloric_acid_10.yaml",)
    results = cli.generate(list(written), tmp_path)
    printed = capsys.readouterr().out

    assert results[0]["unidentified_components"] == [UNIDENTIFIED]
    assert f"unidentified: {UNIDENTIFIED}" in printed
    assert "needs_review" in printed


def test_the_cli_line_omits_the_phrase_when_there_is_nothing_to_say(
    tmp_path: Path, capsys: Any
) -> None:
    """No noise on a clean run."""
    from sds_agent import cli

    cli.generate([MIXTURE_DIR / "m3_hydrochloric_acid_10.yaml"], tmp_path)
    assert "unidentified:" not in capsys.readouterr().out


# ==========================================================================================
# A component with no concentration
# ==========================================================================================

NO_CONCENTRATION_MIXTURE = MixtureInput(
    components=[
        # The hazardous component is the one left without a concentration, which is the
        # dangerous direction: it is excluded from every rule, so the acid disappears.
        Component(iupac_name=IDENTIFIED, display_name="hydrogen chloride"),
        Component(iupac_name="oxidane", concentration_pct=88.5, display_name="water"),
    ]
)


@pytest.fixture(scope="module")
def no_concentration_run() -> Any:
    """A mixture where one component carries no concentration."""
    return final_state(NO_CONCENTRATION_MIXTURE)


def test_a_missing_concentration_gives_needs_review(no_concentration_run: Any) -> None:
    """The partial case, which ``L0.input.no_concentrations`` does not cover.

    L0 blocks only when *nothing* has a concentration. One component without one passed every
    layer, and the hazardous component was the one excluded, so the sheet came back empty.
    """
    report = no_concentration_run.final_compliance
    assert report.status == "needs_review"
    assert report.failed_check_ids == ["L5.components.all_concentrations_given"]
    assert report.components_without_concentration == [IDENTIFIED]
    assert no_concentration_run.input_issues == [], "L0 does not see the partial case"


def test_the_missing_concentration_reason_names_the_component(no_concentration_run: Any) -> None:
    """Named, with the remedy."""
    detail = no_concentration_run.final_compliance.check(
        "L5.components.all_concentrations_given"
    ).detail
    assert repr(IDENTIFIED) in detail
    assert "% w/w" in detail
    assert any(IDENTIFIED in reason for reason in no_concentration_run.final_compliance.reasons)


def test_the_premise_of_the_concentration_check(no_concentration_run: Any) -> None:
    """The component really did count for nothing, which is why this blocks."""
    assert no_concentration_run.classification.hazards == []
    assert no_concentration_run.classification.label.signal_word is None


def test_a_mixture_with_every_concentration_passes(identified_run: Any) -> None:
    """The check is about absence, not about the values."""
    report = identified_run.final_compliance
    assert report.check("L5.components.all_concentrations_given").passed is True
    assert report.components_without_concentration == []


# ==========================================================================================
# Identified, but no classification from any source
# ==========================================================================================

PHANTOM = "phantomic acid"
"""A stand-in for a hazardous substance absent from Annex VI and from PubChem's C&L relay.

Built as a record rather than resolved, because the shape is what matters: this is exactly
what ``data/service.py`` returns when a name resolves, has no curated Annex VI row, and
PubChem's C&L relay has nothing — ``resolved=True`` with an empty classification list and no
data gap at all.
"""


def stub_provider() -> Any:
    """A provider returning the phantom record beside the real water record."""
    from sds_agent.data.snapshot import load_snapshot

    phantom = SubstanceRecord(
        input_name=PHANTOM,
        resolved=True,
        cid=999999,
        cas="99999-99-9",
        preferred_name=PHANTOM,
    )
    water = load_snapshot()["oxidane"]
    return lambda mixture: {PHANTOM: phantom, "oxidane": water}


@pytest.fixture(scope="module")
def phantom_run() -> Any:
    """50 % of a substance nothing has data for, in water."""
    mixture = MixtureInput(
        components=[
            Component(iupac_name=PHANTOM, concentration_pct=50),
            Component(iupac_name="oxidane", concentration_pct=50, display_name="water"),
        ]
    )
    return final_state(mixture, substance_provider=stub_provider())


def test_an_identified_component_with_no_classification_gives_needs_review(
    phantom_run: Any,
) -> None:
    """An empty classification list is not evidence of safety.

    Before this check the run produced zero hazards, zero data gaps — the resolver records
    none on this path — and L5 approved it. Nothing in the output said anything was missing.
    """
    report = phantom_run.final_compliance
    assert report.status == "needs_review"
    assert report.failed_check_ids == ["L5.components.hazard_data_present"]
    assert report.components_without_hazard_data == [PHANTOM]


def test_the_phantom_reason_names_it_and_both_remedies(phantom_run: Any) -> None:
    """Either supply the data, or supply a source saying there is none to supply."""
    detail = phantom_run.final_compliance.check("L5.components.hazard_data_present").detail
    assert f"no hazard classification found for: {PHANTOM!r}" in detail
    assert "data/curated/substances.yaml" in detail
    assert "data/curated/known_not_classified.yaml" in detail


def test_the_run_really_recorded_no_data_gap(phantom_run: Any) -> None:
    """The gap the resolver does not record is why a check was needed at all."""
    from sds_agent.graph.nodes import resolver_gaps

    assert phantom_run.classification.hazards == []
    assert phantom_run.classification.data_gaps == []
    assert resolver_gaps(phantom_run.substances) == []


def test_water_alone_is_not_flagged(identified_run: Any) -> None:
    """Water carries no classification either, and is on the list, so it must not fail.

    This is the check's whole risk: if the list did not work, every document in the project
    would fail on water, and the pressure would be to weaken the check rather than source it.
    """
    report = identified_run.final_compliance
    assert report.components_without_hazard_data == []
    assert report.check("L5.components.hazard_data_present").passed is True

    from sds_agent.data.snapshot import load_snapshot

    water = load_snapshot()["oxidane"]
    assert water.resolved is True
    assert water.classifications == [], "water is the case the list exists for"


def test_water_would_be_flagged_without_the_list(identified_run: Any) -> None:
    """The exemption comes from the list, not from a special case for water in the code."""
    from sds_agent.verification.compliance import components_without_hazard_data, sections_of

    found = components_without_hazard_data(
        sections_of(identified_run.sds),
        identified_run.substances,
        known_not_classified_path="data/curated/does-not-exist.yaml",
    )
    assert found == ["oxidane"]


# ==========================================================================================
# The known-not-classified list
# ==========================================================================================


def test_the_list_entry_for_water_quotes_a_real_source() -> None:
    """An entry suppresses a compliance failure, so it may not rest on nothing.

    The quoted statement is checked against the committed PubChem payload it came from, so a
    paraphrase or a remembered sentence fails this test.
    """
    import json

    from sds_agent.data.known_not_classified import load_known_not_classified

    entry = load_known_not_classified()["7732-18-5"]
    assert entry.cid == 962
    assert "oxidane" in entry.names
    assert entry.source.source_type == "pubchem"
    assert entry.dissent, "a notified aggregate is not unanimous, and the entry must say so"

    payload = json.dumps(json.load(open("tests/fixtures/pugview_ghs_962.json", encoding="utf-8")))
    assert entry.statement.strip() in payload, "the statement is not in the cited payload"


def test_an_entry_with_no_statement_is_rejected(tmp_path: Path) -> None:
    """The loader refuses an entry that cites nothing, rather than silently trusting it."""
    from sds_agent.data.known_not_classified import (
        KnownNotClassifiedError,
        load_known_not_classified,
    )

    path = tmp_path / "bad.yaml"
    path.write_text(
        "substances:\n  1-2-3:\n    source:\n      source_type: pubchem\n"
        "      reference: somewhere\n",
        encoding="utf-8",
    )
    with pytest.raises(KnownNotClassifiedError, match="no 'statement'"):
        load_known_not_classified(path)


def test_an_entry_with_no_source_is_rejected(tmp_path: Path) -> None:
    """A quoted statement with no provenance is a value written from memory."""
    from sds_agent.data.known_not_classified import (
        KnownNotClassifiedError,
        load_known_not_classified,
    )

    path = tmp_path / "bad.yaml"
    path.write_text("substances:\n  1-2-3:\n    statement: it is harmless\n", encoding="utf-8")
    with pytest.raises(KnownNotClassifiedError, match="no 'source'"):
        load_known_not_classified(path)


def test_a_missing_list_is_not_an_error(tmp_path: Path) -> None:
    """An absent exception table means every unclassified substance is reported."""
    from sds_agent.data.known_not_classified import load_known_not_classified

    assert load_known_not_classified(tmp_path / "absent.yaml") == {}


# ==========================================================================================
# The outputs, for the two new cases
# ==========================================================================================


def test_the_banner_names_a_component_with_no_concentration(no_concentration_run: Any) -> None:
    """Named above the hazard table, like an unidentified one."""
    run = from_state(no_concentration_run, "no-concentration")
    text = sds_markdown(run)
    banner = text[: text.index("**This run**")]

    assert f"**Component(s) with no concentration: {IDENTIFIED}.**" in banner
    assert "Treat the hazards shown as incomplete." in banner


def test_the_banner_names_a_component_with_no_hazard_data(phantom_run: Any) -> None:
    """The wording a reader needs: no classification was found, not none exists."""
    run = from_state(phantom_run, "phantom")
    text = sds_markdown(run)
    banner = text[: text.index("**This run**")]

    assert f"**No hazard classification found for: {PHANTOM}.**" in banner
    assert "Treat the hazards shown as incomplete." in banner


def test_the_json_lists_both_new_cases(no_concentration_run: Any, phantom_run: Any) -> None:
    """Top-level keys beside the status, always present."""
    missing = json.loads(dumps(from_state(no_concentration_run, "no-concentration")))
    assert missing["components_without_concentration"] == [IDENTIFIED]
    assert missing["components_without_hazard_data"] == []

    phantom = json.loads(dumps(from_state(phantom_run, "phantom")))
    assert phantom["components_without_hazard_data"] == [PHANTOM]
    assert phantom["components_without_concentration"] == []


def test_the_cli_line_names_both_new_cases(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    """``no concentration: <names>`` on the line a user reads."""
    from sds_agent import cli

    monkeypatch.setattr(cli, "load_mixture", lambda path: NO_CONCENTRATION_MIXTURE)
    results = cli.generate([MIXTURE_DIR / "m3_hydrochloric_acid_10.yaml"], tmp_path)
    printed = capsys.readouterr().out

    assert results[0]["components_without_concentration"] == [IDENTIFIED]
    assert f"no concentration: {IDENTIFIED}" in printed
    assert "unidentified:" not in printed, "only the problem that happened is named"
