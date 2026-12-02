#!/usr/bin/env python3
"""Build ``data/curated/substances.yaml`` from the official EU CLP Annex VI table.

The Annex VI table is the only source that publishes the "Specific Conc. Limits, M-factors and
ATE" column, so it is the only source this project takes those values from.

ECHA serves its Annex VI pages behind a WAF that refuses automated clients, so the download
cannot be scripted. Fetch the Table 3 spreadsheet once in a browser from

    https://echa.europa.eu/information-on-chemicals/annex-vi-to-clp

save it under ``data/cache/`` (not committed), and point this script at it::

    uv run python scripts/build_curated_substances.py --xlsx data/cache/annex_vi_table3.xlsx

The script never guesses: an unreadable file, a missing column or an unknown classification
abbreviation stops it with a non-zero exit code and nothing written.

A CAS number with several Annex VI rows (a gas entry and an aqueous-solution entry, say) is
never resolved silently. The first run prints the alternatives and writes a proposal into
``data/curated/annex_vi_selection.yaml``; the chosen row is used only once that file records an
index number and a reason.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sds_agent.data.clp_mapping import (  # noqa: E402
    UnknownNotationError,
    map_annex_vi_code,
    pair_class_codes_with_h_codes,
    pair_m_factors_with_classes,
    parse_ates,
    parse_concentration_band,
    strip_footnotes,
)

ECHA_PAGE = "https://echa.europa.eu/information-on-chemicals/annex-vi-to-clp"
CURATED_PATH = Path("data/curated/substances.yaml")
SELECTION_PATH = Path("data/curated/annex_vi_selection.yaml")

EVALUATION_CAS: dict[str, str] = {
    "64-17-5": "ethanol",
    "7732-18-5": "oxidane (water)",
    "1330-20-7": "dimethylbenzene (xylene, mixed isomers)",
    "95-47-6": "1,2-dimethylbenzene (o-xylene)",
    "108-38-3": "1,3-dimethylbenzene (m-xylene)",
    "106-42-3": "1,4-dimethylbenzene (p-xylene)",
    "100-41-4": "ethylbenzene",
    "108-88-3": "toluene",
    "71-43-2": "benzene",
    "7647-01-0": "chlorane (hydrogen chloride)",
    "7681-52-9": "sodium hypochlorite",
    "1310-73-2": "sodium hydroxide",
    "50-00-0": "formaldehyde",
    "67-56-1": "methanol",
    "7722-84-1": "hydrogen peroxide",
}
"""The substances the evaluation mixtures use, by CAS."""

EVALUATION_EC_NUMBERS: dict[str, str] = {
    "7647-01-0": "231-595-7",
}
"""EC numbers to match as well as the CAS, for entries that carry no CAS of their own.

The ``hydrochloric acid ... %`` solution entry (index 017-002-01-X) has ``CAS: -`` and shares
EC 231-595-7 with the hydrogen chloride gas entry, so without this it cannot be found at all.
"""

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "index_number": ("index no", "index number"),
    "name": ("chemical name", "international chemical identification"),
    "ec_number": ("ec no", "ec number"),
    "atp": ("atp",),
    "cas": ("cas no", "cas number"),
    "hazard_codes": (
        "hazard class and category code(s)",
        "hazard class and category codes",
    ),
    "h_codes": (
        "classification hazard statement code(s)",
        "hazard statement code(s)",
        "hazard statement codes",
    ),
    "limits": (
        "m, scl, ate",
        "specific conc. limits, m-factors and ate",
        "specific concentration limits, m-factors and ate",
        "specific conc. limits, m-factors",
    ),
    "notes": ("notes",),
}


class BuildError(RuntimeError):
    """The spreadsheet could not be read the way this script expects."""


def find_header_row(rows: list[list[Any]]) -> tuple[int, dict[str, int]]:
    """Locate the header row and map our field names onto its column indexes."""
    for row_index, row in enumerate(rows[:40]):
        cells = {
            str(cell).strip().lower(): index for index, cell in enumerate(row) if cell is not None
        }
        if not cells:
            continue
        mapping: dict[str, int] = {}
        for field, aliases in COLUMN_ALIASES.items():
            for alias in aliases:
                for text, index in cells.items():
                    if text.startswith(alias):
                        mapping[field] = index
                        break
                if field in mapping:
                    break
        if {"index_number", "cas", "hazard_codes", "h_codes"} <= set(mapping):
            return row_index, mapping
    raise BuildError(
        "could not find the Annex VI header row. Expected columns including "
        f"{sorted(COLUMN_ALIASES)}. Is this the Table 3 spreadsheet?"
    )


IDENTIFIER_SUFFIX_RE = re.compile(r"\s*\[\d+\]\s*$")
HISTORY_SHEET_NAMES = frozenset({"history"})
"""The History sheet lists every past version of each entry; only current rows are used."""


def split_identifiers(cell: str) -> list[str]:
    """Split a CAS or EC cell that lists several substances, e.g. ``95-47-6 [1]``."""
    values: list[str] = []
    for chunk in str(cell).replace(";", "\n").split("\n"):
        cleaned = IDENTIFIER_SUFFIX_RE.sub("", chunk).strip()
        if cleaned and cleaned != "-":
            values.append(cleaned)
    return values


def read_cell(row: list[Any], columns: dict[str, int], field: str) -> str:
    """One cell of a row as stripped text, or an empty string when absent."""
    index = columns.get(field)
    if index is None or index >= len(row) or row[index] is None:
        return ""
    return str(row[index]).strip()


def read_rows(xlsx_path: Path, ec_numbers: dict[str, str]) -> list[dict[str, Any]]:
    """Read every current Annex VI row that matches an evaluation substance.

    Matching is by CAS, and also by EC number, because some entries carry no CAS of their own:
    the ``hydrochloric acid ... %`` solution entry has ``CAS: -`` and is only reachable through
    the EC number it shares with the gas entry.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as error:  # pragma: no cover - dependency is declared
        raise BuildError("openpyxl is required: uv add --dev openpyxl") from error

    workbook = load_workbook(xlsx_path, read_only=True, data_only=True)
    for sheet in workbook.worksheets:
        if sheet.title.strip().lower() in HISTORY_SHEET_NAMES:
            continue
        rows = [list(row) for row in sheet.iter_rows(values_only=True)]
        try:
            header_index, columns = find_header_row(rows)
        except BuildError:
            continue

        wanted: list[dict[str, Any]] = []
        for row in rows[header_index + 1 :]:
            cas_values = split_identifiers(read_cell(row, columns, "cas"))
            ec_values = split_identifiers(read_cell(row, columns, "ec_number"))
            matched_cas = [value for value in cas_values if value in EVALUATION_CAS]
            matched_by_ec = [cas for cas, ec in ec_numbers.items() if ec and ec in ec_values]
            if not matched_cas and not matched_by_ec:
                continue

            entry = {field: read_cell(row, columns, field) for field in columns}
            entry["matched_cas"] = sorted(set(matched_cas) | set(matched_by_ec))
            entry["matched_via"] = "cas" if matched_cas else "ec"
            wanted.append(entry)
        if wanted:
            return wanted
    raise BuildError(
        "no rows matched the evaluation substances. Either this is the wrong file or the CAS "
        "and EC columns are formatted differently."
    )


def split_codes(text: str) -> list[str]:
    """Split a multi-line or semicolon-separated Annex VI cell into codes."""
    parts: list[str] = []
    for chunk in text.replace("\n", ";").split(";"):
        cleaned = " ".join(chunk.split())
        if cleaned:
            parts.append(cleaned)
    return parts


def parse_row(row: dict[str, Any]) -> dict[str, Any]:
    """Turn one Annex VI row into a curated entry, failing loudly on unknown notation."""
    class_codes = split_codes(row.get("hazard_codes", ""))
    h_codes = split_codes(row.get("h_codes", ""))
    index_number = row.get("index_number")

    try:
        paired = pair_class_codes_with_h_codes(class_codes, h_codes)
    except UnknownNotationError as error:
        raise BuildError(f"index {index_number}: {error}") from error

    classifications: list[dict[str, Any]] = []
    out_of_scope: list[str] = []
    for class_code, h_code, minimum in paired:
        if h_code is None:
            out_of_scope.append(class_code)
            continue
        try:
            mapped = map_annex_vi_code(class_code, h_code)
        except UnknownNotationError as error:
            raise BuildError(f"index {index_number}: {error}") from error
        if mapped is None:
            out_of_scope.append(class_code)
            continue
        abbreviation, _, category = class_code.rpartition(" ")
        classifications.append(
            {
                "abbreviation": abbreviation or class_code,
                "category": category,
                "h_code": h_code,
                "notes": "*" if minimum else "",
            }
        )

    limits_text = row.get("limits", "")
    scls: list[dict[str, Any]] = []
    skipped_limits: list[str] = []
    # One SCL per line, written "<class code>; <H-code>: <band>". The semicolon separates the
    # class code from the H-code inside an entry, so lines must not be split on it.
    for chunk in limits_text.split("\n"):
        if "C" not in chunk or "%" not in chunk:
            continue
        band = parse_concentration_band(chunk)
        if band is None:
            continue
        head, _, _ = chunk.partition(":")
        codes = split_codes(head)
        if not codes:
            continue
        code, _ = strip_footnotes(codes[0])
        if code.upper().startswith("EUH"):
            skipped_limits.append(chunk.strip())
            continue
        h_code = next((strip_footnotes(c)[0] for c in split_codes(head) if c.startswith("H")), None)
        try:
            mapped = map_annex_vi_code(code, h_code)
        except UnknownNotationError as error:
            raise BuildError(f"index {index_number}: SCL {chunk.strip()!r}: {error}") from error
        if mapped is None:
            skipped_limits.append(chunk.strip())
            continue
        abbreviation, _, category = code.rpartition(" ")
        scls.append(
            {
                "abbreviation": abbreviation or code,
                "category": category,
                "h_code": h_code,
                "lower_pct": band.lower_pct,
                "upper_pct": band.upper_pct,
                "raw_text": band.raw_text,
            }
        )

    try:
        m_factors, m_notes = pair_m_factors_with_classes(limits_text, class_codes)
        ates = parse_ates(limits_text)
    except UnknownNotationError as error:
        raise BuildError(f"index {index_number}: {error}") from error

    return {
        "index_number": index_number,
        "atp": row.get("atp", ""),
        "name": row.get("name"),
        "ec_number": row.get("ec_number"),
        "classifications": classifications,
        "scls": scls,
        "m_factors": m_factors,
        "ates": [{k: v for k, v in ate.items() if k != "raw_text"} for ate in ates],
        "notes": row.get("notes", ""),
        "raw_limits_text": limits_text,
        "parse_notes": [
            *(f"{code} is out of scope for this engine" for code in out_of_scope),
            *m_notes,
            *(f"limit not applicable to this engine: {text}" for text in skipped_limits),
        ],
    }


def describe_candidate(parsed: dict[str, Any]) -> dict[str, Any]:
    """A reviewable summary of one candidate row."""
    return {
        "index_number": parsed["index_number"],
        "atp": parsed["atp"],
        "name": parsed["name"],
        "classifications": [
            f"{c['abbreviation']} {c['category']}; {c['h_code']}"
            + (" (minimum classification *)" if c["notes"] else "")
            for c in parsed["classifications"]
        ],
        "scls": [s["raw_text"] for s in parsed["scls"]],
        "m_factors": parsed["m_factors"],
        "ates": [f"{a['route']} = {a['value']} {a['unit']}" for a in parsed["ates"]],
    }


def write_selection_proposal(
    multi: dict[str, list[dict[str, Any]]],
    proposals: dict[str, str],
    existing: dict[str, Any],
) -> None:
    """Write a proposal for every CAS with more than one current Annex VI row."""
    selections: dict[str, Any] = {}
    for cas, candidates in multi.items():
        chosen = proposals.get(cas) or candidates[0]["index_number"]
        reason = (
            "PROPOSED: the aqueous-solution entry, because the evaluation mixtures are "
            "aqueous; confirm before this is used"
        )
        kept = existing.get(cas) or {}
        if kept.get("index_number") and "PROPOSED" not in str(kept.get("reason", "")):
            selections[cas] = kept
            continue
        selections[cas] = {
            "index_number": chosen,
            "reason": reason,
            "substance": EVALUATION_CAS.get(cas, cas),
            "alternatives": [describe_candidate(c) for c in candidates],
        }
    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_PATH.write_text(
        yaml.safe_dump({"selections": selections}, sort_keys=True, allow_unicode=True, width=100),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    """Parse the spreadsheet into the curated file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, help="the Annex VI Table 3 spreadsheet")
    parser.add_argument("--version", default="", help='e.g. "ATP 23 (Reg. (EU) 2025/1222)"')
    parser.add_argument("--output", type=Path, default=CURATED_PATH)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="parse and print everything without writing the curated file",
    )
    parser.add_argument(
        "--propose",
        action="append",
        default=[],
        metavar="CAS=INDEX",
        help="propose an index number for a multi-row CAS",
    )
    args = parser.parse_args(argv)

    if args.xlsx is None or not args.xlsx.exists():
        print(
            "ERROR: no Annex VI spreadsheet given.\n\n"
            f"ECHA ({ECHA_PAGE}) serves its pages behind a WAF that refuses automated\n"
            "clients, so this script cannot download the file. Save the Table 3 spreadsheet\n"
            "from a browser into data/cache/ and re-run with --xlsx <path>.\n\n"
            "Nothing was written. No hazard values are ever substituted.",
            file=sys.stderr,
        )
        return 2

    proposals = dict(item.split("=", 1) for item in args.propose if "=" in item)

    try:
        rows = read_rows(args.xlsx, EVALUATION_EC_NUMBERS)
        parsed_rows = [{**parse_row(row), "matched_cas": row["matched_cas"]} for row in rows]
    except BuildError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    by_cas: dict[str, list[dict[str, Any]]] = {}
    for parsed in parsed_rows:
        for cas in parsed["matched_cas"]:
            by_cas.setdefault(cas, []).append(parsed)

    multi = {cas: candidates for cas, candidates in by_cas.items() if len(candidates) > 1}
    existing = {}
    if SELECTION_PATH.exists():
        existing = (yaml.safe_load(SELECTION_PATH.read_text(encoding="utf-8")) or {}).get(
            "selections"
        ) or {}

    for cas, candidates in multi.items():
        print(f"\n{cas} ({EVALUATION_CAS[cas]}) has {len(candidates)} current Annex VI rows:")
        for candidate in candidates:
            summary = describe_candidate(candidate)
            print(f"  - index {summary['index_number']} ({summary['atp']}): {summary['name']}")
            print(f"      classifications: {', '.join(summary['classifications']) or '-'}")
            print(f"      SCLs           : {'; '.join(summary['scls']) or '-'}")
            print(f"      M-factors      : {summary['m_factors'] or '-'}")
            print(f"      ATEs           : {', '.join(summary['ates']) or '-'}")

    if multi:
        write_selection_proposal(multi, proposals, existing)

    unconfirmed = [
        cas
        for cas in multi
        if "PROPOSED"
        in str(
            (
                (yaml.safe_load(SELECTION_PATH.read_text(encoding="utf-8")) or {}).get("selections")
                or {}
            )
            .get(cas, {})
            .get("reason", "PROPOSED")
        )
    ]

    source = {
        "name": "EU CLP Annex VI, Table 3 (harmonised classification and labelling)",
        "version": args.version or "unspecified; pass --version",
        "url": ECHA_PAGE,
        "retrieved_date": dt.date.today().isoformat(),
        "local_file": str(args.xlsx),
    }

    substances: dict[str, Any] = {}
    for cas, candidates in by_cas.items():
        chosen = candidates[0]
        if len(candidates) > 1:
            wanted = str(
                proposals.get(cas)
                or existing.get(cas, {}).get("index_number")
                or candidates[0]["index_number"]
            )
            chosen = next(
                (c for c in candidates if str(c["index_number"]) == wanted), candidates[0]
            )
        entry = {k: v for k, v in chosen.items() if k != "matched_cas"}
        entry["source"] = source
        substances[cas] = entry

    print_parsed_table(substances)

    missing = sorted(set(EVALUATION_CAS) - set(substances))
    print(
        f"\nnot harmonised (no Annex VI entry): "
        f"{', '.join(EVALUATION_CAS[c] for c in missing) or 'none'}"
    )

    if unconfirmed:
        print(
            f"\nSTOPPED: {len(unconfirmed)} CAS number(s) have several current Annex VI rows "
            f"and no confirmed choice: {', '.join(unconfirmed)}.\n"
            f"Proposals were written to {SELECTION_PATH}. Replace the PROPOSED reason with "
            "your own to confirm, then re-run.\n"
            f"{args.output} was NOT written.",
            file=sys.stderr,
        )
        return 3

    if args.dry_run:
        print(f"\n--dry-run given: {args.output} not written")
        return 0

    payload = {
        "metadata": {
            **source,
            "not_harmonised": {cas: EVALUATION_CAS[cas] for cas in missing},
            "not_harmonised_note": (
                "These evaluation substances have no Annex VI entry, so they carry no "
                "harmonised classification. Their classifications come from PubChem instead."
            ),
        },
        "substances": substances,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(payload, sort_keys=True, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    print(f"\nwritten: {args.output} ({len(substances)} entries)")
    return 0


def print_parsed_table(substances: dict[str, Any]) -> None:
    """Print what was parsed for every matched substance."""
    print("\n=== parsed Annex VI data ===")
    for cas, entry in sorted(substances.items(), key=lambda kv: EVALUATION_CAS[kv[0]]):
        print(
            f"\n{EVALUATION_CAS[cas]}  (CAS {cas}, index {entry['index_number']}, {entry['atp']})"
        )
        print(f"  name  : {entry['name']}")
        for item in entry["classifications"]:
            minimum = "  [minimum classification *]" if item["notes"] else ""
            print(f"  class : {item['abbreviation']} {item['category']}; {item['h_code']}{minimum}")
        for scl in entry["scls"]:
            bounds = (
                f"{scl['lower_pct']}"
                if scl["upper_pct"] is None
                else (f"{scl['lower_pct']}-{scl['upper_pct']}")
            )
            print(
                f"  SCL   : {scl['abbreviation']} {scl['category']}; {scl['h_code']}: "
                f"{bounds}%   ({scl['raw_text']})"
            )
        for kind, value in (entry["m_factors"] or {}).items():
            print(f"  M     : aquatic {kind} M = {value}")
        for ate in entry["ates"]:
            print(f"  ATE   : {ate['route']} = {ate['value']} {ate['unit']}")
        for note in entry.get("parse_notes") or []:
            print(f"  note  : {note}")
        if entry.get("notes"):
            print(f"  Annex VI notes: {entry['notes']!r}")


if __name__ == "__main__":
    raise SystemExit(main())
