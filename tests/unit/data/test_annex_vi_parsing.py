"""Annex VI spreadsheet parsing, driven by small fixture rows rather than the real file.

The rows below are shaped exactly like the ECHA table but hold only what each test needs.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook

from sds_agent.data.clp_mapping import (
    UnknownNotationError,
    pair_class_codes_with_h_codes,
    pair_m_factors_with_classes,
    strip_footnotes,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_curated_substances.py"

HEADERS = [
    "Index No",
    "ATP",
    "CELEX",
    "Chemical Name",
    "EC No",
    "CAS No",
    "Hazard Class and Category Code(s)",
    "Classification Hazard Statement Code(s)",
    "Labelling Pictogram, Signal Word Code(s)",
    "Labelling Hazard Statement Code(s)",
    "Labelling Suppl. Hazard Statement Code(s)",
    "M, SCL, ATE",
    "Notes",
    "Comment",
    "In application",
    "EUR-Lex Link",
]
DISCLAIMER = (
    "DISCLAIMER:\nThis is an unofficial excel table containing the substances with harmonised "
    "classification and labelling up until the 23rd Adaptation to Technical Progress, i.e. "
    "Commission Delegated Regulation (EU) No 2025/1222 of 20 June 2025."
)


def build_sheet(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write a miniature Annex VI spreadsheet with the real header layout."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "ATP23"
    sheet.append([DISCLAIMER])
    sheet.append([])
    sheet.append(HEADERS)
    for row in rows:
        sheet.append([row.get(header, "") for header in HEADERS])
    workbook.save(path)
    return path


@pytest.fixture(scope="module")
def script() -> Any:
    """The build script, imported from its path since scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("build_curated_substances", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def row(**overrides: Any) -> dict[str, Any]:
    """One fixture row, keyed by the real column headers."""
    base = {
        "Index No": "999-999-00-0",
        "ATP": "CLP00",
        "Chemical Name": "test substance",
        "EC No": "",
        "CAS No": "",
        "Hazard Class and Category Code(s)": "",
        "Classification Hazard Statement Code(s)": "",
        "M, SCL, ATE": "",
        "Notes": "",
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------------------
# EC-number matching when the row carries no CAS
# --------------------------------------------------------------------------------------


def test_row_with_cas_dash_is_found_by_ec_number(script: Any, tmp_path: Path) -> None:
    """An Annex VI entry with ``CAS: -`` is only reachable through its EC number.

    This is the aqueous hydrochloric acid case: index 017-002-01-X carries no CAS of its own
    and shares EC 231-595-7 with the gas entry.
    """
    path = build_sheet(
        [
            row(
                **{
                    "Index No": "017-002-00-2",
                    "Chemical Name": "hydrogen chloride",
                    "EC No": "231-595-7",
                    "CAS No": "7647-01-0",
                    "Hazard Class and Category Code(s)": "Press. Gas\nAcute Tox. 3 *\n"
                    "Skin Corr. 1A",
                    "Classification Hazard Statement Code(s)": "H331\nH314",
                }
            ),
            row(
                **{
                    "Index No": "017-002-01-X",
                    "Chemical Name": "hydrochloric acid ... %",
                    "EC No": "231-595-7",
                    "CAS No": "-",
                    "Hazard Class and Category Code(s)": "STOT SE 3\nSkin Corr. 1B",
                    "Classification Hazard Statement Code(s)": "H335\nH314",
                    "M, SCL, ATE": "Skin Corr. 1B; H314: C ≥ 25.0%",
                }
            ),
        ],
        tmp_path / "mini.xlsx",
    )
    found = script.read_rows(path, {"7647-01-0": "231-595-7"})
    assert len(found) == 2
    by_index = {entry["index_number"]: entry for entry in found}
    assert by_index["017-002-00-2"]["matched_via"] == "cas"
    assert by_index["017-002-01-X"]["matched_via"] == "ec"
    assert by_index["017-002-01-X"]["matched_cas"] == ["7647-01-0"]


def test_without_ec_matching_the_solution_entry_is_missed(script: Any, tmp_path: Path) -> None:
    """Matching on CAS alone silently loses the entry that holds the SCLs."""
    path = build_sheet(
        [
            row(
                **{
                    "Index No": "017-002-01-X",
                    "EC No": "231-595-7",
                    "CAS No": "-",
                    "Hazard Class and Category Code(s)": "Skin Corr. 1B",
                    "Classification Hazard Statement Code(s)": "H314",
                }
            )
        ],
        tmp_path / "mini.xlsx",
    )
    with pytest.raises(script.BuildError, match="no rows matched"):
        script.read_rows(path, {})


# --------------------------------------------------------------------------------------
# Multi-CAS cells with [n] suffixes
# --------------------------------------------------------------------------------------


def test_multi_cas_row_matches_every_listed_isomer(script: Any, tmp_path: Path) -> None:
    """One row can cover several substances, each CAS tagged ``[n]``.

    This is the xylene entry: index 601-022-00-9 lists o-, p- and m-xylene plus mixed xylene,
    and all four are evaluation substances, so all four match the one row.
    """
    path = build_sheet(
        [
            row(
                **{
                    "Index No": "601-022-00-9",
                    "Chemical Name": "o-xylene [1]\np-xylene [2]\nm-xylene [3]\nxylene [4]",
                    "CAS No": "95-47-6 [1]\n106-42-3 [2]\n108-38-3 [3]\n1330-20-7 [4]",
                    "Hazard Class and Category Code(s)": "Flam. Liq. 3\nAcute Tox. 4 *\n"
                    "Acute Tox. 4 *\nSkin Irrit. 2",
                    "Classification Hazard Statement Code(s)": "H226\nH332\nH312\nH315",
                    "Notes": "C",
                }
            )
        ],
        tmp_path / "mini.xlsx",
    )
    found = script.read_rows(path, {})
    assert len(found) == 1
    assert found[0]["matched_cas"] == ["106-42-3", "108-38-3", "1330-20-7", "95-47-6"]


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("95-47-6 [1]\n106-42-3 [2]", ["95-47-6", "106-42-3"]),
        ("7647-01-0", ["7647-01-0"]),
        ("-", []),
        ("", []),
        ("50-00-0 [1]; 67-56-1 [2]", ["50-00-0", "67-56-1"]),
    ],
)
def test_identifier_splitting(script: Any, cell: str, expected: list[str]) -> None:
    """Bracketed suffixes are stripped and placeholder dashes dropped."""
    assert script.split_identifiers(cell) == expected


# --------------------------------------------------------------------------------------
# Bare M-factor lines
# --------------------------------------------------------------------------------------


def test_bare_m_factors_pair_positionally_with_aquatic_classes() -> None:
    """``M = 10`` then ``M = 1`` follow the order of the aquatic classes listed.

    This is the sodium hypochlorite case. Getting it backwards turns H410 into H411.
    """
    factors, notes = pair_m_factors_with_classes(
        "M = 10\nM = 1\nEUH031: C ≥ 5.0%",
        ["Skin Corr. 1B", "Eye Dam. 1", "Aquatic Acute 1", "Aquatic Chronic 1"],
    )
    assert factors == {"acute": 10, "chronic": 1}
    assert len(notes) == 2
    assert "Aquatic Acute" in notes[0]
    assert "Aquatic Chronic" in notes[1]


def test_labelled_m_factors_need_no_pairing() -> None:
    """When Annex VI names the class, the label is used rather than the position."""
    factors, notes = pair_m_factors_with_classes(
        "Aquatic Acute 1: M = 100; Aquatic Chronic 1: M = 10",
        ["Aquatic Acute 1", "Aquatic Chronic 1"],
    )
    assert factors == {"acute": 100, "chronic": 10}
    assert notes == []


def test_single_bare_m_factor_pairs_with_the_only_aquatic_class() -> None:
    """One M value and one aquatic class pair unambiguously."""
    factors, _ = pair_m_factors_with_classes("M = 10", ["Aquatic Chronic 1"])
    assert factors == {"chronic": 10}


def test_more_m_factors_than_aquatic_classes_is_refused() -> None:
    """Too many M values to place is an error, not a guess."""
    with pytest.raises(UnknownNotationError, match="refusing to guess"):
        pair_m_factors_with_classes("M = 10\nM = 1\nM = 100", ["Aquatic Acute 1"])


def test_no_m_factors_gives_nothing() -> None:
    """A limits column without M-factors produces none."""
    factors, notes = pair_m_factors_with_classes("Skin Corr. 1B; H314: C ≥ 25.0%", [])
    assert factors == {}
    assert notes == []


# --------------------------------------------------------------------------------------
# The single-asterisk minimum-classification rule
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "cleaned", "minimum"),
    [
        ("Acute Tox. 4 *", "Acute Tox. 4", True),
        ("Acute Tox. 3 *", "Acute Tox. 3", True),
        ("H370 **", "H370", False),
        ("Ox. Liq. 1 ****", "Ox. Liq. 1", False),
        ("Skin Corr. 1A", "Skin Corr. 1A", False),
        ("H373 (hearing organs)", "H373", False),
        ("STOT RE 2 (hearing organs)", "STOT RE 2", False),
    ],
)
def test_only_a_single_asterisk_means_minimum_classification(
    code: str, cleaned: str, minimum: bool
) -> None:
    """One asterisk marks a minimum classification; two or four are plain footnote marks."""
    assert strip_footnotes(code) == (cleaned, minimum)


def test_minimum_marker_reaches_the_parsed_row(script: Any, tmp_path: Path) -> None:
    """A single-asterisk class is recorded as a minimum classification on the entry."""
    path = build_sheet(
        [
            row(
                **{
                    "CAS No": "67-56-1",
                    "Hazard Class and Category Code(s)": "Flam. Liq. 2\nAcute Tox. 3 *\nSTOT SE 1",
                    "Classification Hazard Statement Code(s)": "H225\nH301\nH370 **",
                }
            )
        ],
        tmp_path / "mini.xlsx",
    )
    parsed = script.parse_row(script.read_rows(path, {})[0])
    by_code = {item["h_code"]: item for item in parsed["classifications"]}
    assert by_code["H301"]["notes"] == "*"
    assert by_code["H225"]["notes"] == ""
    assert by_code["H370"]["notes"] == ""


# --------------------------------------------------------------------------------------
# Class to H-code pairing
# --------------------------------------------------------------------------------------


def test_class_without_an_h_code_does_not_shift_the_pairing() -> None:
    """``Press. Gas`` has no hazard statement, so the remaining codes must not slide up."""
    paired = pair_class_codes_with_h_codes(
        ["Press. Gas", "Acute Tox. 3 *", "Skin Corr. 1A"], ["H331", "H314"]
    )
    assert paired == [
        ("Press. Gas", None, False),
        ("Acute Tox. 3", "H331", True),
        ("Skin Corr. 1A", "H314", False),
    ]


def test_repeated_acute_toxicity_classes_keep_their_routes() -> None:
    """Three identical ``Acute Tox. 3`` entries resolve to inhalation, dermal and oral."""
    paired = pair_class_codes_with_h_codes(
        ["Acute Tox. 3 *", "Acute Tox. 3 *", "Acute Tox. 3 *"], ["H331", "H311", "H301"]
    )
    assert [h_code for _, h_code, _ in paired] == ["H331", "H311", "H301"]


def test_unpairable_class_is_refused() -> None:
    """A class with no matching hazard statement stops the build."""
    with pytest.raises(UnknownNotationError, match="no matching hazard statement"):
        pair_class_codes_with_h_codes(["Skin Corr. 1A"], ["H225"])


# --------------------------------------------------------------------------------------
# Header detection
# --------------------------------------------------------------------------------------


def test_header_row_is_found_below_the_disclaimer(script: Any, tmp_path: Path) -> None:
    """The real file puts a disclaimer above the header row."""
    path = build_sheet([row(**{"CAS No": "64-17-5"})], tmp_path / "mini.xlsx")
    from openpyxl import load_workbook

    rows = [list(r) for r in load_workbook(path, read_only=True).active.iter_rows(values_only=True)]
    header_index, columns = script.find_header_row(rows)
    assert header_index == 2
    assert columns["limits"] == HEADERS.index("M, SCL, ATE")
    assert columns["h_codes"] == HEADERS.index("Classification Hazard Statement Code(s)")


def test_unrecognised_sheet_is_refused(script: Any, tmp_path: Path) -> None:
    """A spreadsheet without the Annex VI columns stops the build."""
    workbook = Workbook()
    workbook.active.append(["something", "else"])
    path = tmp_path / "wrong.xlsx"
    workbook.save(path)
    with pytest.raises(script.BuildError):
        script.read_rows(path, {})
