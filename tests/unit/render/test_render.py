"""The two outputs: the JSON document and the PDF-ready Markdown.

What these tests hold is what a reader of the files relies on: every section is there, the
classification is the rule engine's, nothing that was found is missing from the appendices,
and two runs on the same input produce the same file.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from sds_agent.models import VerificationIssue
from sds_agent.render import (
    ANNEX_VI_VERSION,
    GHS_VERSION,
    RenderedRun,
    dumps,
    not_determined_fields,
    sds_json,
    sds_markdown,
    write_run,
)
from sds_agent.render.markdown import (
    SECTION_TITLES,
    commit_note,
    margin_text,
    passed_banner,
    retry_note,
)
from sds_agent.verification.compliance import CHECK_IDS
from tests.unit.render.conftest import render_mixture

# ==========================================================================================
# JSON
# ==========================================================================================


def test_the_json_carries_all_sixteen_sections(run: RenderedRun) -> None:
    """The document half of the file is the sheet, whole."""
    document = sds_json(run)["document"]
    assert [f"section_{number}" for number in range(1, 17)] == [
        key for key in document if key.startswith("section_") and key != "section_status"
    ]
    assert len(document["section_status"]) == 16


def test_the_json_manifest_pins_the_run(run: RenderedRun) -> None:
    """Everything needed to reproduce a document: the input, the data, the code, the mode."""
    manifest = sds_json(run)["manifest"]
    assert manifest["mode"] == "template"
    assert manifest["rule_pack"] == run.classification.rule_pack
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["input_sha256"])
    assert manifest["data_versions"]["annex_vi"] == ANNEX_VI_VERSION
    assert manifest["data_versions"]["ghs"] == GHS_VERSION
    assert re.fullmatch(r"[0-9a-f]{40}|unavailable", manifest["data_versions"]["git_commit"])
    # A document generated from an edited working tree is not reproducible from the commit
    # alone, and the manifest has to say so rather than leave a reader to assume otherwise.
    assert manifest["data_versions"]["git_dirty"] in (True, False, None)
    assert manifest["run_id"] and manifest["created_at"]


def test_the_manifest_records_an_edited_working_tree(run: RenderedRun) -> None:
    """``git_dirty`` is reported as given, so a caller can pin it for a reproducible build."""
    assert sds_json(replace(run, dirty=True))["manifest"]["data_versions"]["git_dirty"] is True
    assert sds_json(replace(run, dirty=False))["manifest"]["data_versions"]["git_dirty"] is False


def test_the_json_carries_the_verification_report(run: RenderedRun) -> None:
    """L0 to L5 in one place: every check, every finding, grouped by layer."""
    report = sds_json(run)["verification"]
    assert [check["id"] for check in report["checks"]] == list(CHECK_IDS)
    assert report["status"] == run.compliance.status
    assert sorted(report["issues_by_layer"]) == ["L0", "L1", "L2", "L3", "L4", "L5"]
    reported = sum(len(found) for found in report["issues_by_layer"].values())
    assert reported == len(run.issues) == report["issue_counts"]["total"]


def test_the_json_carries_every_derivation(run: RenderedRun) -> None:
    """One entry per classified hazard, with the rule and the margin that decided it."""
    derivations = sds_json(run)["derivations"]
    assert [row["h_code"] for row in derivations] == [
        hazard.h_code for hazard in run.classification.hazards
    ]
    assert all(row["rule_id"] and row["computation"] and row["citation"] for row in derivations)
    # #41: the margin and the unit it is measured in travel together, here as well.
    for row, hazard in zip(derivations, run.classification.hazards, strict=True):
        assert row["margin_pct"] == hazard.derivation.margin_pct
        assert row["margin_unit"] == hazard.derivation.margin_unit


def test_the_json_carries_every_data_gap(run: RenderedRun) -> None:
    """Both sources, each gap saying which one raised it."""
    gaps = sds_json(run)["data_gaps"]
    assert len(gaps) == len(run.compliance.data_gaps)
    assert {gap["raised_by"] for gap in gaps} <= {"rule_engine", "resolver"}


def test_two_runs_differ_only_in_the_run_id_and_the_timestamp() -> None:
    """The output is diffable, so the same input must produce the same file."""
    first = json.loads(dumps(render_mixture("m1_ethanol_70")))
    second = json.loads(dumps(render_mixture("m1_ethanol_70")))

    assert first["manifest"]["run_id"] != second["manifest"]["run_id"]
    for payload in (first, second):
        payload["manifest"]["run_id"] = "pinned"
        payload["manifest"]["created_at"] = "pinned"
    assert first == second


def test_the_key_order_is_stable(run: RenderedRun) -> None:
    """Keys are in a fixed order rather than sorted, and the order is part of the contract."""
    assert list(sds_json(run)) == [
        "schema",
        "name",
        "product_name",
        "status",
        "unidentified_components",
        "components_without_concentration",
        "components_without_hazard_data",
        "manifest",
        "document",
        "verification",
        "data_gaps",
        "derivations",
    ]


# ==========================================================================================
# Markdown
# ==========================================================================================


def test_the_markdown_has_all_sixteen_section_headings(run: RenderedRun) -> None:
    """Numbered 1 to 16, with the Annex 4 heading on each."""
    text = sds_markdown(run)
    for number, title in SECTION_TITLES.items():
        assert f"## Section {number} — {title}" in text
    assert re.findall(r"^## Section (\d+) —", text, re.MULTILINE) == [
        str(number) for number in range(1, 17)
    ]


def test_the_markdown_has_the_three_appendices(run: RenderedRun) -> None:
    """A, B and C, in that order, after Section 16."""
    text = sds_markdown(run)
    headings = re.findall(r"^## (Appendix [ABC]) —", text, re.MULTILINE)
    assert headings == ["Appendix A", "Appendix B", "Appendix C"]
    assert text.index("## Appendix A") > text.index("## Section 16")


def test_the_markdown_opens_with_the_product_and_the_status(run: RenderedRun) -> None:
    """The verdict is the first thing under the title, whichever way it went."""
    text = sds_markdown(run)
    assert text.startswith(f"# Safety Data Sheet — {run.product_name}")
    assert run.status == "approved"
    assert "**VERIFICATION PASSED**" in text
    assert f"- **Mode:** {run.mode}" in text


def test_a_passing_banner_never_claims_a_complete_sheet(run: RenderedRun) -> None:
    """Every check passing is not the same claim as every field being filled in."""
    count = run.not_determined_count
    assert count > 0, "a template-mode sheet is mostly stated absences"
    assert passed_banner(count) == (
        f"**VERIFICATION PASSED** — {count} field(s) not determined; not a complete SDS "
        "until they are filled (see Appendix C)."
    )
    text = sds_markdown(run)
    assert passed_banner(count) in text
    # The banner sends the reader to Appendix C, so the count has to be there too, and so
    # does the distinction the banner is making.
    appendix = _appendix(text, "C")
    assert f"**Fields not determined: {count}**" in appendix
    assert (
        "Verification passing means no check found an error, not that the sheet is complete "
        "or correct." in appendix
    )


@pytest.mark.parametrize(
    ("dirty", "note"),
    [(True, "uncommitted changes"), (False, "clean"), (None, "no git checkout")],
)
def test_the_header_shows_the_working_tree_state(
    run: RenderedRun, dirty: bool | None, note: str
) -> None:
    """The commit alone cannot say whether the document is reproducible from it.

    An edited tree, a clean one and a question that could not be answered are three different
    facts, and a reader of the header has to be able to tell them apart.
    """
    # Assigned after construction rather than passed in: a run built with ``dirty=None`` asks
    # git the question itself, so None has to be set on the finished object to stand for
    # "there was no checkout to ask".
    pinned = replace(run, dirty=True)
    pinned.dirty = dirty
    commit = run.manifest()["data_versions"]["git_commit"]

    assert commit_note(commit, dirty) == f"{commit} ({note})"
    assert f"code {commit} ({note})" in sds_markdown(pinned)


def test_a_complete_sheet_gets_the_short_banner() -> None:
    """Nothing undetermined, nothing to warn about: the banner says only that it passed."""
    assert passed_banner(0) == "**VERIFICATION PASSED**"
    assert "not a complete SDS" not in passed_banner(0)


def test_the_banner_counts_the_absences_inside_lists(run: RenderedRun) -> None:
    """Section 9's properties are where most of the absences are, so they have to count."""
    absences = not_determined_fields(run.sds)
    assert len(absences[9]) == len(run.sds.section_9.properties)
    assert run.not_determined_count == sum(len(names) for names in absences.values())


def test_a_sheet_needing_review_says_so_with_its_reasons(run: RenderedRun) -> None:
    """A sheet that still needs review must not be mistaken for one that does not."""
    compliance = run.compliance.model_copy(
        update={"status": "needs_review", "reasons": ["L5.injected: a reason a reader must see"]}
    )
    text = sds_markdown(replace(run, compliance=compliance))
    assert "**Status: NEEDS REVIEW**" in text
    assert "- L5.injected: a reason a reader must see" in text
    assert "**Status: APPROVED**" not in text


def test_the_markdown_states_the_label_in_full(run: RenderedRun) -> None:
    """H and P statements with code and text; pictograms as codes."""
    text = sds_markdown(run)
    label = run.classification.label
    for statement in (*label.hazard_statements, *label.precautionary_statements):
        assert f"- {statement.code} — {statement.text}" in text
    for pictogram in label.pictograms:
        assert pictogram in text
    assert f"**Signal word:** {label.signal_word}" in text


def test_appendix_a_explains_every_hazard(run: RenderedRun) -> None:
    """rule_id, inputs, computation, citation and the margin, per hazard."""
    appendix = _appendix(sds_markdown(run), "A")
    for hazard in run.classification.hazards:
        derivation = hazard.derivation
        assert f"### {hazard.h_code}" in appendix
        assert f"`{derivation.rule_id}`" in appendix
        assert derivation.computation in appendix
        assert derivation.citation in appendix
        for item in derivation.inputs:
            assert item.component in appendix
    assert "Margin to threshold" in appendix


def test_appendix_a_prints_each_margin_with_its_unit(run: RenderedRun) -> None:
    """The number alone meant nothing, which is what #41 was about.

    Appendix A used to print it bare under a paragraph explaining that it might be either of
    two things. The unit is now on the line with the number, and the paragraph is gone.
    """
    appendix = _appendix(sds_markdown(run), "A")
    for hazard in run.classification.hazards:
        derivation = hazard.derivation
        assert (
            f"**Margin to threshold:** "
            f"{margin_text(derivation.margin_pct, derivation.margin_unit)}" in appendix
        )
    assert "% of threshold" in appendix, "m4 is classified by summation"
    assert "explains both readings" not in appendix
    assert "in percentage points. A positive margin" not in appendix


@pytest.mark.parametrize(
    ("margin", "unit", "expected"),
    [
        (130.0, "percent_of_threshold", "+130 % of threshold"),
        (3.5, "percentage_points", "+3.5 percentage points"),
        (-0.4, "percentage_points", "-0.4 percentage points"),
        (100.0, "percent_of_estimate", "+100 % above the computed ATE_mix"),
        (None, "not_applicable", "not applicable to this rule"),
    ],
)
def test_a_margin_reads_as_a_quantity_with_a_unit(
    margin: float | None, unit: str, expected: str
) -> None:
    """Each unit has its own wording, so two margins cannot be mistaken for one quantity."""
    assert margin_text(margin, unit) == expected


def test_appendix_b_lists_every_data_gap(run: RenderedRun) -> None:
    """Whatever the resolver and the engine recorded, with its impact."""
    appendix = _appendix(sds_markdown(run), "B")
    if not run.compliance.data_gaps:
        assert "No data gap was recorded" in appendix
        return
    for gap in run.compliance.data_gaps:
        assert gap.field in appendix
        assert gap.recommendation in appendix


def test_appendix_c_carries_every_check_and_every_finding(run: RenderedRun) -> None:
    """Nothing a layer found may be missing from the report a reviewer reads."""
    appendix = _appendix(sds_markdown(run), "C")
    for check_id in CHECK_IDS:
        assert f"`{check_id}`" in appendix
    for one in run.issues:
        assert f"`{one.rule_id}`" in appendix
    assert run.compliance.llm_review in appendix


def test_appendix_c_names_a_section_needing_review(run: RenderedRun) -> None:
    """A flagged section is named in the appendix and on its own heading."""
    flagged = run.sds.model_copy(
        update={"section_status": {**run.sds.section_status, 9: "needs_review"}}
    )
    issue = VerificationIssue(
        layer="L3",
        section=9,
        field=None,
        rule_id="L3.injected",
        message="injected",
        severity="error",
    )
    compliance = run.compliance.model_copy(
        update={"status": "needs_review", "needs_review_sections": {9: [f"L3 {issue.rule_id}"]}}
    )
    text = sds_markdown(replace(run, sds=flagged, compliance=compliance))

    assert "## Section 9 — Physical and chemical properties *(needs review)*" in text
    assert "- **Section 9:**" in _appendix(text, "C")


def test_citations_become_footnotes(run: RenderedRun) -> None:
    """A citation is a footnote, defined once however many fields rest on it."""
    text = sds_markdown(run)
    markers = {int(number) for number in re.findall(r"\[\^(\d+)\]", text)}
    definitions = re.findall(r"^\[\^(\d+)\]: (.+)$", text, re.MULTILINE)
    assert definitions, "the sheet cites provisions, so there must be footnote definitions"
    assert {int(number) for number, _ in definitions} == markers
    assert len({number for number, _ in definitions}) == len(definitions)
    assert any("UN GHS Rev.11" in body for _, body in definitions)


def test_the_markdown_has_no_raw_html(run: RenderedRun) -> None:
    """Plain Markdown only, so pandoc needs no configuration and no extension."""
    text = sds_markdown(run)
    assert not re.search(r"</?(div|span|br|table|img|p|b|i)\b", text, re.IGNORECASE)


def _appendix(text: str, letter: str) -> str:
    """One appendix, from its heading to the next ``##``."""
    start = text.index(f"## Appendix {letter} —")
    rest = text[start + 3 :]
    end = rest.find("\n## ")
    return rest if end == -1 else rest[:end]


# ==========================================================================================
# Writing the files
# ==========================================================================================


def test_write_run_writes_both_files(run: RenderedRun, tmp_path: Path) -> None:
    """``<name>.json`` and ``<name>.md``, in a folder it creates if need be."""
    paths = write_run(run, tmp_path / "nested" / "out")
    assert paths["json"].name == f"{run.name}.json"
    assert paths["markdown"].name == f"{run.name}.md"
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["name"] == run.name
    assert paths["markdown"].read_text(encoding="utf-8").startswith("# Safety Data Sheet")


@pytest.mark.parametrize(
    "path", [p for p in Path("eval/mixtures").glob("*.yaml")], ids=lambda p: p.stem
)
def test_every_mixture_renders(path: Path) -> None:
    """All six evaluation mixtures produce both outputs without special-casing."""
    rendered = render_mixture(path.stem)
    assert json.loads(dumps(rendered))["name"] == path.stem
    text = sds_markdown(rendered)
    assert text.count("## Section ") == 16
    assert text.endswith("\n")


def test_appendix_c_separates_blocking_from_advisory_findings(run: RenderedRun) -> None:
    """A reader must be able to tell which findings held the document and which did not."""
    appendix = _appendix(sds_markdown(run), "C")
    assert (
        f"Auditor (L4): {len(run.compliance.blocking_audit_findings)} blocking finding(s), "
        f"{len(run.compliance.advisory_audit_findings)} advisory" in appendix
    )
    assert run.compliance.advisory_audit_findings, "the template auditor raises advisory notes"
    assert run.compliance.blocking_audit_findings == []
    for finding in run.compliance.advisory_audit_findings:
        assert f"`{finding.rule_id}`" in appendix


def test_the_manifest_and_the_header_record_the_retries(run: RenderedRun) -> None:
    """A sheet accepted first time and one accepted on a third attempt are different objects.

    The counts lived in the graph state and reached neither output, so a reader could not tell
    that a section had been rejected twice before it was accepted.
    """
    manifest = run.manifest()
    assert manifest["retries"] == run.retries
    assert f"- **Retries:** {retry_note(run.retries)}" in sds_markdown(run)

    retried = replace(run, retries={"tox_eco_reg": 1, "emergency_response": 2})
    text = sds_markdown(retried)
    assert "emergency_response retried 2×, tox_eco_reg retried 1×" in text
    assert retried.manifest()["retries"] == {"emergency_response": 2, "tox_eco_reg": 1}


def test_no_retries_is_said_rather_than_left_out() -> None:
    """Otherwise a reader cannot tell "none" from "not recorded"."""
    assert retry_note({}).startswith("none —")
    assert "first attempt" in retry_note({})


def test_the_retries_come_from_the_run_not_from_the_renderer(run: RenderedRun) -> None:
    """``from_state`` reads ``retry_counts``, and drops the agents that needed none."""
    from sds_agent.render import from_state

    class FakeState:
        """A finished state with two agents retried and one not."""

        def __init__(self, real: RenderedRun) -> None:
            self.sds = real.sds
            self.classification = real.classification
            self.final_compliance = real.compliance
            self.substances = {}
            self.grounding = "none, in a test"
            self.retry_counts = {"tox_eco_reg": 2, "handling_exposure": 0}
            self.input = real.sds.section_3

    rendered = from_state(FakeState(run), "x")
    assert rendered.retries == {"tox_eco_reg": 2}, "an agent that needed none is left out"


def test_the_manifest_and_the_header_record_the_grounding_state(run: RenderedRun) -> None:
    """Whether the book was open is not derivable from the sheet, so it is written down.

    Both answers are a sentence. In this suite the index is deliberately absent, which is the
    state CI runs in, so the run reports that and names it as the reason.
    """
    manifest = run.manifest()
    assert manifest["grounding"] == run.grounding
    assert manifest["grounding"].startswith("none, "), manifest["grounding"]
    assert f"- **Grounding:** {run.grounding}" in sds_markdown(run)
    assert sds_json(run)["manifest"]["grounding"] == run.grounding


def test_the_header_reports_a_grounded_run_with_its_size(run: RenderedRun) -> None:
    """And the other answer, worded as the index: the count is what makes it checkable."""
    grounded = replace(run, grounding="Purple Book index (1899 chunks)")
    assert "- **Grounding:** Purple Book index (1899 chunks)" in sds_markdown(grounded)
