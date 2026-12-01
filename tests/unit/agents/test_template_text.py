"""Rendering GHS statements as a safety data sheet should print them.

Annex 3 writes its statements with notation for the supplier to resolve. The cleanup here is
display-only: ``ghs_codes.json`` keeps every statement exactly as published, and the citation
still points at the statement, so a reviewer can see what was dropped.
"""

import json
from pathlib import Path

import pytest

from sds_agent.agents.template import (
    deduplicate_sentences,
    display_text,
    join_statements,
)
from sds_agent.graph import run_sds
from sds_agent.models import CitedText, Component, MixtureInput

GHS_CODES_PATH = Path("src/sds_agent/rule_engine/data/ghs_codes.json")


@pytest.mark.parametrize(
    ("published", "printed"),
    [
        # The two strings the fix was specified against.
        ("Wash with plenty of water/...", "Wash with plenty of water."),
        (
            "Wash hands [and ...] thoroughly after handling.",
            "Wash hands thoroughly after handling.",
        ),
        # Other notation that really appears in the statement table.
        (
            "Use explosion-proof [electrical/ventilating/lighting/.../] equipment.",
            "Use explosion-proof equipment.",
        ),
        (
            "Do not subject to grinding/shock/friction/...",
            "Do not subject to grinding/shock/friction.",
        ),
        (
            "Wear protective gloves/protective clothing/eye protection/face protection/"
            "hearing protection/...",
            "Wear protective gloves/protective clothing/eye protection/face protection/"
            "hearing protection.",
        ),
        (
            "IF ON SKIN: Immerse in cool water [or wrap in wet bandages].",
            "IF ON SKIN: Immerse in cool water.",
        ),
        (
            "[In case of inadequate ventilation] Wear respiratory protection.",
            "Wear respiratory protection.",
        ),
        # A statement with no notation is printed unchanged.
        ("Keep container tightly closed.", "Keep container tightly closed."),
        # A hazard statement has no full stop in the table, so one is added.
        ("Causes skin irritation", "Causes skin irritation."),
    ],
)
def test_placeholder_notation_is_cleaned_for_display(published: str, printed: str) -> None:
    """Each form of supplier notation is removed rather than printed or filled in."""
    assert display_text(published) == printed


def test_double_spaces_are_collapsed() -> None:
    """Removing notation leaves gaps, which would otherwise show in the sheet."""
    assert display_text("Keep  cool   and dry") == "Keep cool and dry."
    assert "  " not in display_text("Wash hands [and ...]  thoroughly after handling.")


def test_a_unicode_ellipsis_is_treated_as_a_placeholder() -> None:
    """Some entries use the single-character ellipsis instead of three dots."""
    assert display_text("Specify appropriate material…") == "Specify appropriate material."


def test_statements_are_joined_as_separate_sentences() -> None:
    """The exact case the fix was specified against."""
    joined = join_statements(
        [
            "Causes skin irritation",
            "Causes serious eye irritation",
            "May cause respiratory irritation",
        ]
    )
    expected = (
        "Causes skin irritation. Causes serious eye irritation. May cause respiratory irritation."
    )
    assert joined == expected


def test_a_statement_that_already_ends_in_a_full_stop_gains_nothing() -> None:
    """No doubled punctuation where the table already punctuates."""
    joined = join_statements(["Keep container tightly closed.", "Store locked up."])
    assert joined == "Keep container tightly closed. Store locked up."
    assert ".." not in joined


def test_a_route_marker_flows_into_the_statement_after_it() -> None:
    """``IF SWALLOWED:`` opens a sentence the next statement finishes.

    Fourteen precautionary statements are a bare route marker ending in a colon, so neither a
    full stop nor a semicolon belongs after one.
    """
    joined = join_statements(["IF SWALLOWED:", "Rinse mouth"])
    assert joined == "IF SWALLOWED: Rinse mouth."
    assert ":." not in joined
    assert ":;" not in joined


# ------------------------------------------------------------------------------------------
# Repeated sentences
# ------------------------------------------------------------------------------------------


def test_an_overlapping_statement_is_not_said_twice() -> None:
    """P264 and P264+P265 share a sentence, so the field must print it once.

    The two statement texts come straight from the table, so this is the real overlap the
    rule engine produces, not a constructed one.
    """
    statements = json.loads(GHS_CODES_PATH.read_text(encoding="utf-8"))["precautionary_statements"]
    assert statements["P264"]["text"] == "Wash hands [and ...] thoroughly after handling."
    assert statements["P264+P265"]["text"] == (
        "Wash hands [and ...] thoroughly after handling. Do not touch eyes."
    )

    joined = join_statements([statements["P264"]["text"], statements["P264+P265"]["text"]])
    assert joined == "Wash hands thoroughly after handling. Do not touch eyes."
    assert joined.count("Wash hands thoroughly after handling.") == 1


def test_de_duplication_ignores_case_and_spacing() -> None:
    """The same instruction is the same instruction however it is written."""
    assert deduplicate_sentences("Keep cool. KEEP   cool. Store locked up.") == (
        "Keep cool. Store locked up."
    )


def test_de_duplication_keeps_the_first_occurrence() -> None:
    """Order is the order the rule engine selected the statements in."""
    assert deduplicate_sentences("First sentence. Second sentence. FIRST SENTENCE.") == (
        "First sentence. Second sentence."
    )


def test_different_sentences_are_all_kept() -> None:
    """Only exact repeats go; nothing is collapsed on resemblance."""
    text = (
        "Get medical help if you feel unwell. IF SKIN irritation occurs: Get emergency "
        "medical help. If eye irritation persists: Get emergency medical help."
    )
    assert deduplicate_sentences(text) == text


def test_a_colon_does_not_split_a_sentence() -> None:
    """``IF SKIN irritation occurs: Get emergency medical help.`` is one instruction.

    Splitting on the colon would make "Get emergency medical help." a sentence of its own and
    de-duplicate away the route it belongs to.
    """
    text = (
        "IF SKIN irritation occurs: Get emergency medical help. "
        "If eye irritation persists: Get emergency medical help."
    )
    assert deduplicate_sentences(text) == text


def test_m3_safe_handling_says_each_instruction_once(m3: MixtureInput) -> None:
    """The field that showed the repeat, end to end."""
    handling = run_sds(m3).section_7.safe_handling
    assert isinstance(handling, CitedText)
    assert handling.text.count("Wash hands thoroughly after handling.") == 1
    assert "UN GHS Rev.11 Annex 3, P264" in handling.citations
    assert "UN GHS Rev.11 Annex 3, P264+P265" in handling.citations


@pytest.mark.parametrize("path", sorted(Path("eval/mixtures").glob("*.yaml")), ids=lambda p: p.stem)
def test_no_prose_field_repeats_a_sentence(path: Path) -> None:
    """Across every mixture, no field says the same thing twice."""
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    sheet = run_sds(MixtureInput(components=[Component(**c) for c in payload["components"]]))
    for number in range(1, 17):
        for name, value in sheet.section(number).model_dump().items():
            for text in _texts(value):
                sentences = [
                    " ".join(part.split()).casefold() for part in text.split(". ") if part.strip()
                ]
                assert len(sentences) == len(set(sentences)), f"section {number}.{name}: {text}"


def test_joining_nothing_gives_nothing() -> None:
    """An empty field stays empty, so the caller can state the absence instead."""
    assert join_statements([]) == ""
    assert join_statements(["", "   "]) == ""


# ------------------------------------------------------------------------------------------
# The published data must stay as published
# ------------------------------------------------------------------------------------------


def test_the_statement_table_is_untouched() -> None:
    """Cleanup is display-only: the source keeps the notation Annex 3 prints."""
    table = json.loads(GHS_CODES_PATH.read_text(encoding="utf-8"))
    assert table["precautionary_statements"]["P302+P352"]["text"] == (
        "IF ON SKIN: Wash with plenty of water/..."
    )
    assert table["precautionary_statements"]["P264"]["text"] == (
        "Wash hands [and ...] thoroughly after handling."
    )


# ------------------------------------------------------------------------------------------
# End to end, on the mixture the fix was checked against
# ------------------------------------------------------------------------------------------


@pytest.fixture
def m3() -> MixtureInput:
    """Hydrochloric acid 10%."""
    import yaml

    payload = yaml.safe_load(
        Path("eval/mixtures/m3_hydrochloric_acid_10.yaml").read_text(encoding="utf-8")
    )
    return MixtureInput(components=[Component(**c) for c in payload["components"]])


def test_m3_symptoms_read_as_sentences(m3: MixtureInput) -> None:
    """The field the fix was specified against."""
    symptoms = run_sds(m3).section_4.symptoms_and_effects
    assert isinstance(symptoms, CitedText)
    assert symptoms.text.endswith(
        "Causes skin irritation. Causes serious eye irritation. May cause respiratory irritation."
    )


def test_m3_prose_carries_no_placeholder_notation(m3: MixtureInput) -> None:
    """No field anywhere in the sheet prints notation meant for the supplier."""
    sheet = run_sds(m3)
    for number in range(1, 17):
        for name, value in sheet.section(number).model_dump().items():
            for text in _texts(value):
                assert "..." not in text, f"section {number}.{name}"
                assert "[" not in text, f"section {number}.{name}"
                assert "  " not in text, f"section {number}.{name}"


def test_m3_citations_are_unchanged_by_the_cleanup(m3: MixtureInput) -> None:
    """Cleaning the wording must not change what the wording is attributed to."""
    skin = run_sds(m3).section_4.skin_contact
    assert isinstance(skin, CitedText)
    assert skin.citations == [
        "UN GHS Rev.11 Annex 3, P302+P352",
        "UN GHS Rev.11 Annex 3, P332+P317",
        "UN GHS Rev.11 Annex 3, P362+P364",
    ]
    assert "Wash with plenty of water." in skin.text


def _texts(value: object) -> list[str]:
    """Every rendered prose string inside one serialised field."""
    if isinstance(value, dict):
        return [str(value["text"])] if value.get("text") else []
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    return []
