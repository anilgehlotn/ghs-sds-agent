#!/usr/bin/env python3
"""Build ``src/sds_agent/rule_engine/data/ghs_codes.json`` from the PubChem GHS summary.

PubChem's GHS Classification Summary is public-domain NCBI data. The page is a static HTML
table whose cells are labelled with ``dl="..."`` attributes, so it is parsed directly rather
than scraped loosely. Every parse step is checked, and the script exits non-zero rather than
writing a partial or guessed dataset.

One value is derived rather than copied: the page defines the atomic precautionary statements
but only *references* combined codes such as ``P301+P330+P331``. GHS combined statements are
the concatenation of their parts, so those texts are composed from the atomic texts on the same
page and marked ``"text_source": "composed"`` with the parts listed. Nothing is invented.

Usage::

    uv run python scripts/build_ghs_codes.py                 # fetch and write
    uv run python scripts/build_ghs_codes.py --html page.html # parse a saved copy
    uv run python scripts/build_ghs_codes.py --check          # parse without writing
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

SOURCE_URL = "https://pubchem.ncbi.nlm.nih.gov/ghs/"
SOURCE_NAME = "PubChem GHS Classification Summary (NCBI, public domain)"
USER_AGENT = "ghs-sds-agent-build-script/0.1"
DEFAULT_OUTPUT = Path("src/sds_agent/rule_engine/data/ghs_codes.json")

PRECAUTIONARY_GROUPS = ("general", "prevention", "response", "storage", "disposal")
HAZARD_CELL_LABELS = {
    "text": "Hazard Statement",
    "hazard_class": "Hazard Class",
    "category": "Category",
}
PRECAUTIONARY_CELL_LABELS = {
    "prevention": "Precautionary: Prevention",
    "response": "Precautionary: Response",
    "storage": "Precautionary: Storage",
    "disposal": "Precautionary: Disposal",
}

ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.DOTALL)
H_CODE_RE = re.compile(r'<td dl="H-Code" id="([^"]+)">')
CELL_RE = re.compile(r'<td dl="([^"]*)"[^>]*>(.*?)</td>', re.DOTALL)
PICTOGRAM_RE = re.compile(r"/images/ghs/(GHS\d{2})\.svg")
P_GROUP_RE = re.compile(
    r"<h3>([^<]*?)Precautionary Statements</h3>(.*?)(?=<h3>|</p>\s*<h2|\Z)", re.DOTALL
)
P_ENTRY_RE = re.compile(r'<b id="(P[0-9+]+)">[^<]*</b>\s*(.*?)(?=<br>|</p>)', re.DOTALL)
REVISION_RE = re.compile(r"\(Rev\.\s*(\d+),\s*(\d{4})\)")
OBSOLETE_MARKER = "Obsolete"

HAZARD_CODE_RE = re.compile(r"^(?:EU)?H\d{3}[A-Za-z]{0,3}$")


class ParseError(RuntimeError):
    """Raised when the page does not look the way this parser expects."""


def strip_tags(fragment: str) -> str:
    """Plain text of an HTML fragment, with entities resolved and spacing tidied."""
    without_tags = re.sub(r"<[^>]+>", "", fragment)
    return re.sub(r"\s+", " ", html.unescape(without_tags)).strip()


def fetch_page() -> str:
    """Download the source page. This is the only network access in the project."""
    import httpx

    response = httpx.get(
        SOURCE_URL, headers={"User-Agent": USER_AGENT}, timeout=60.0, follow_redirects=True
    )
    response.raise_for_status()
    return response.text


def parse_revision(page: str) -> str:
    """The GHS revision the page states, e.g. ``Rev. 11 (2025)``."""
    match = REVISION_RE.search(page)
    if match is None:
        raise ParseError("could not find the GHS revision on the page")
    return f"Rev. {match.group(1)} ({match.group(2)})"


def split_codes(cell: str) -> list[str]:
    """The P-codes listed in one table cell; ``-`` means none."""
    text = strip_tags(cell)
    if not text or text == "-":
        return []
    return [code.strip() for code in text.split(",") if code.strip() and code.strip() != "-"]


def parse_hazard_statements(page: str) -> dict[str, dict[str, Any]]:
    """Parse the GHS Hazard Statements table.

    A code may appear in more than one row when it covers several classes or categories, so
    rows are merged: classes accumulate, pictograms and P-codes are unioned, and a signal word
    conflict keeps the more severe word and records both.
    """
    statements: dict[str, dict[str, Any]] = {}
    for row in ROW_RE.finditer(page):
        body = row.group(1)
        code_match = H_CODE_RE.search(body)
        if code_match is None:
            continue
        code = strip_tags(code_match.group(1))
        if not HAZARD_CODE_RE.match(code):
            continue

        cells = {label: fragment for label, fragment in CELL_RE.findall(body)}
        missing = [label for label in HAZARD_CELL_LABELS.values() if label not in cells]
        if missing:
            raise ParseError(f"{code}: row is missing the cells {missing}")

        text = strip_tags(cells[HAZARD_CELL_LABELS["text"]])
        obsolete = OBSOLETE_MARKER in cells[HAZARD_CELL_LABELS["text"]]
        if obsolete:
            text = re.sub(r"^\(\s*Obsolete\s*\)\s*", "", text).strip()
        if not text:
            raise ParseError(f"{code}: empty hazard statement text")

        pictograms = sorted(set(PICTOGRAM_RE.findall(cells.get("Pictogram", ""))))
        signal_word = strip_tags(cells.get("Signal Word", "")) or None
        if signal_word not in {None, "Danger", "Warning", "-"}:
            raise ParseError(f"{code}: unexpected signal word {signal_word!r}")
        if signal_word == "-":
            signal_word = None

        entry = statements.setdefault(
            code,
            {
                "code": code,
                "text": text,
                "classes": [],
                "pictograms": [],
                "signal_word": signal_word,
                "signal_words": [],
                "precautionary_codes": {group: [] for group in PRECAUTIONARY_CELL_LABELS},
                "obsolete": obsolete,
            },
        )
        entry["classes"].append(
            {
                "hazard_class": strip_tags(cells[HAZARD_CELL_LABELS["hazard_class"]]),
                "category": strip_tags(cells[HAZARD_CELL_LABELS["category"]]),
            }
        )
        entry["pictograms"] = sorted(set(entry["pictograms"]) | set(pictograms))
        if signal_word is not None and signal_word not in entry["signal_words"]:
            entry["signal_words"].append(signal_word)
        for group, label in PRECAUTIONARY_CELL_LABELS.items():
            merged = dict.fromkeys(entry["precautionary_codes"][group])
            for p_code in split_codes(cells.get(label, "")):
                merged[p_code] = None
            entry["precautionary_codes"][group] = list(merged)
        entry["obsolete"] = entry["obsolete"] and obsolete

    for entry in statements.values():
        words = entry.pop("signal_words")
        if len(words) > 1:
            entry["signal_word"] = "Danger" if "Danger" in words else words[0]
            entry["signal_word_variants"] = words
        elif words:
            entry["signal_word"] = words[0]
        else:
            entry["signal_word"] = None

    if not statements:
        raise ParseError("no hazard statements were parsed")
    return statements


def parse_precautionary_statements(page: str) -> dict[str, dict[str, Any]]:
    """Parse the atomic precautionary statements, keeping the group each falls under."""
    statements: dict[str, dict[str, Any]] = {}
    groups_seen: list[str] = []
    for group_match in P_GROUP_RE.finditer(page):
        group = group_match.group(1).strip().lower() or "general"
        groups_seen.append(group)
        for code, fragment in P_ENTRY_RE.findall(group_match.group(2)):
            text = strip_tags(fragment)
            obsolete = OBSOLETE_MARKER in fragment
            if obsolete:
                text = re.sub(r"^\(\s*Obsolete\s*\)\s*", "", text).strip()
            if not text:
                raise ParseError(f"{code}: empty precautionary statement text")
            statements[code] = {
                "code": code,
                "text": text,
                "group": group,
                "obsolete": obsolete,
                "text_source": "pubchem",
            }
    missing_groups = [g for g in PRECAUTIONARY_GROUPS if g not in groups_seen]
    if missing_groups:
        raise ParseError(f"precautionary groups not found on the page: {missing_groups}")
    if not statements:
        raise ParseError("no precautionary statements were parsed")
    return statements


def split_combined_code(code: str) -> tuple[list[str], list[str]]:
    """Split a combined code into its mandatory and optional parts.

    GHS writes an optional part in brackets, as in ``P370+P380+P375[+P378]``.
    """
    optional: list[str] = []

    def take_optional(match: re.Match[str]) -> str:
        optional.extend(part for part in match.group(1).split("+") if part)
        return ""

    mandatory_text = re.sub(r"\[\+?([^\]]*)\]", take_optional, code)
    mandatory = [part for part in mandatory_text.split("+") if part]
    return mandatory, optional


def compose_combined_statements(
    hazard_statements: dict[str, dict[str, Any]],
    precautionary_statements: dict[str, dict[str, Any]],
) -> list[str]:
    """Add the combined P-codes the hazard table references, composed from their parts.

    Returns the codes the page references but never defines, which are left without text
    rather than invented. A code is only composed when every one of its parts is defined.
    """
    referenced: set[str] = set()
    for entry in hazard_statements.values():
        for codes in entry["precautionary_codes"].values():
            referenced.update(codes)

    unresolved: list[str] = []
    for code in sorted(referenced - set(precautionary_statements)):
        mandatory, optional = split_combined_code(code)
        if len(mandatory) + len(optional) < 2:
            unresolved.append(code)
            continue
        if any(part not in precautionary_statements for part in mandatory + optional):
            unresolved.append(code)
            continue

        text = " ".join(precautionary_statements[part]["text"] for part in mandatory)
        if optional:
            optional_text = " ".join(precautionary_statements[part]["text"] for part in optional)
            text = f"{text} [{optional_text}]"
        entry = {
            "code": code,
            "text": text,
            "group": precautionary_statements[mandatory[0]]["group"],
            "obsolete": all(precautionary_statements[part]["obsolete"] for part in mandatory),
            "text_source": "composed",
            "composed_from": mandatory + optional,
        }
        if optional:
            entry["optional_parts"] = optional
        precautionary_statements[code] = entry

    return unresolved


def build_dataset(page: str) -> dict[str, Any]:
    """Parse the whole page into the dataset, checking it as we go."""
    hazard_statements = parse_hazard_statements(page)
    precautionary_statements = parse_precautionary_statements(page)
    unresolved = compose_combined_statements(hazard_statements, precautionary_statements)

    for code, entry in hazard_statements.items():
        if not entry["text"]:
            raise ParseError(f"{code}: no hazard statement text")
        if not entry["classes"]:
            raise ParseError(f"{code}: no hazard class")
        for pictogram in entry["pictograms"]:
            if not re.fullmatch(r"GHS0[1-9]", pictogram):
                raise ParseError(f"{code}: unexpected pictogram {pictogram!r}")
    # A pictogram without a signal word is normal, e.g. H411 carries GHS09 and no signal word.

    return {
        "metadata": {
            "source_url": SOURCE_URL,
            "source_name": SOURCE_NAME,
            "ghs_revision": parse_revision(page),
            "retrieved_date": dt.date.today().isoformat(),
            "generator": "scripts/build_ghs_codes.py",
            "notes": (
                "Combined precautionary statements are not defined on the source page; their "
                "text is composed from the atomic statements on the same page, in code order, "
                "and marked text_source=composed."
            ),
            "unresolved_precautionary_codes": unresolved,
            "unresolved_note": (
                "These P-codes are referenced by the hazard table but never defined on the "
                "source page, so no text is available for them. They are deliberately absent "
                "from precautionary_statements: a label builder must omit them and say so "
                "rather than invent the wording."
            ),
        },
        "hazard_statements": dict(sorted(hazard_statements.items())),
        "precautionary_statements": dict(sorted(precautionary_statements.items())),
    }


SPOT_CHECK_CODES = ("H225", "H314", "H319", "H335", "H350", "H400", "H410")


def report(dataset: dict[str, Any]) -> None:
    """Print the counts and the spot-check table."""
    hazard = dataset["hazard_statements"]
    precautionary = dataset["precautionary_statements"]
    composed = [c for c, e in precautionary.items() if e["text_source"] == "composed"]

    print(f"source      : {dataset['metadata']['source_url']}")
    print(f"revision    : {dataset['metadata']['ghs_revision']}")
    print(f"retrieved   : {dataset['metadata']['retrieved_date']}")
    print(f"H-codes     : {len(hazard)}")
    print(f"P-codes     : {len(precautionary)} ({len(composed)} combined, composed from parts)")
    unresolved = dataset["metadata"]["unresolved_precautionary_codes"]
    if unresolved:
        print(f"unresolved  : {', '.join(unresolved)} (referenced but not defined on the page)")
    print()
    header = f"{'code':6} {'pictograms':12} {'signal':8} P-codes"
    print(header)
    print("-" * max(len(header), 76))
    for code in SPOT_CHECK_CODES:
        entry = hazard.get(code)
        if entry is None:
            print(f"{code:6} MISSING FROM DATASET")
            continue
        codes = [c for group in entry["precautionary_codes"].values() for c in group]
        print(
            f"{code:6} {','.join(entry['pictograms']) or '-':12} "
            f"{entry['signal_word'] or '-':8} {', '.join(codes) or '-'}"
        )


def main(argv: list[str] | None = None) -> int:
    """Fetch, parse, report and write."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="parse a saved copy instead of fetching")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="parse and report without writing")
    args = parser.parse_args(argv)

    page = args.html.read_text(encoding="utf-8") if args.html else fetch_page()
    try:
        dataset = build_dataset(page)
    except ParseError as error:
        print(f"ERROR: the page did not parse as expected: {error}", file=sys.stderr)
        return 1

    report(dataset)
    if args.check:
        print("\n--check given: nothing written")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwritten: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
