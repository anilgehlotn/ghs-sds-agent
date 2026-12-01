"""Build the GHS label from the rule engine's mixture hazards.

No LLM and no network: every pictogram, signal word and statement text comes from the generated
PubChem dataset in ``data/ghs_codes.json``. Nothing here invents wording.

Every element the builder drops is explained in the notes it returns alongside the label, so a
reviewer can see why a pictogram or statement is absent.
"""

import json
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

from sds_agent.models import (
    DataGap,
    LabelElements,
    MixtureClassification,
    MixtureHazard,
    Statement,
)
from sds_agent.rule_engine import rules
from sds_agent.rule_engine.engine import ClassificationResult

SignalWord = Literal["Danger", "Warning"]


@lru_cache(maxsize=1)
def load_ghs_codes() -> dict[str, Any]:
    """Load the generated GHS code dataset, cached for the process."""
    source = resources.files("sds_agent.rule_engine.data").joinpath(rules.GHS_CODES_FILENAME)
    with source.open(encoding="utf-8") as handle:
        return json.load(handle)


def base_h_code(h_code: str) -> str:
    """The unsuffixed form of an H-code: ``H360FD`` becomes ``H360``."""
    code = h_code.strip()
    prefix = "EUH" if code.upper().startswith("EUH") else "H"
    digits = "".join(ch for ch in code[len(prefix) :] if ch.isdigit())
    return f"{prefix}{digits}"


def lookup_hazard_statement(h_code: str) -> tuple[dict[str, Any] | None, str | None]:
    """Find an H-code in the dataset, falling back to its base code.

    Returns the dataset entry and a note when the lookup was not exact.
    """
    statements = load_ghs_codes()["hazard_statements"]
    code = h_code.strip()
    if code in statements:
        return statements[code], None

    base = base_h_code(code)
    if base != code and base in statements:
        return statements[base], (
            f"{code} not in the dataset: label elements taken from the base code {base}"
        )
    return None, f"{code} omitted: not found in the GHS code dataset"


def _collect(hazards: list[MixtureHazard]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Resolve each hazard's H-code to a dataset entry, keeping the notes raised on the way."""
    resolved: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    for hazard in hazards:
        entry, note = lookup_hazard_statement(hazard.h_code)
        if note is not None:
            notes.append(note)
        if entry is None:
            continue
        resolved.setdefault(hazard.h_code.strip(), entry)
    return resolved, notes


def _signal_word(entries: dict[str, dict[str, Any]]) -> SignalWord | None:
    """Danger wins over Warning; no signal word at all gives None."""
    words = {entry.get("signal_word") for entry in entries.values()}
    if "Danger" in words:
        return "Danger"
    if "Warning" in words:
        return "Warning"
    return None


def _apply_statement_redundancy(
    entries: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Drop a statement that a more severe one on the same label already covers."""
    notes: list[str] = []
    kept = dict(entries)
    for redundant, covering in rules.REDUNDANT_STATEMENTS.items():
        if redundant in kept and covering in kept:
            del kept[redundant]
            notes.append(
                f"{redundant} omitted: {covering} is present and covers it "
                f"({rules.STATEMENT_REDUNDANCY_RULE.citation})"
            )
    return kept, notes


def _apply_pictogram_precedence(
    entries: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Apply GHS pictogram precedence, tracking which hazard contributes each pictogram.

    GHS07 survives only while some contributing hazard is left after these rules:

    a) GHS06 present removes GHS07 outright.
    b) GHS05 present removes the GHS07 contributed by skin or eye irritation.
    c) GHS08 from respiratory sensitisation removes the GHS07 contributed by skin
       sensitisation and by skin or eye irritation.
    """
    contributors: dict[str, list[str]] = {}
    for code, entry in entries.items():
        for pictogram in entry["pictograms"]:
            contributors.setdefault(pictogram, []).append(code)

    notes: list[str] = []
    citation = rules.PICTOGRAM_PRECEDENCE_RULE.citation
    present = set(contributors)
    exclamation_sources = set(contributors.get(rules.EXCLAMATION_PICTOGRAM, []))

    if not exclamation_sources:
        return sorted(present), notes

    if rules.SKULL_PICTOGRAM in present:
        notes.append(
            f"{rules.EXCLAMATION_PICTOGRAM} omitted: {rules.SKULL_PICTOGRAM} present ({citation})"
        )
        present.discard(rules.EXCLAMATION_PICTOGRAM)
        return sorted(present), notes

    if rules.CORROSION_PICTOGRAM in present:
        displaced = exclamation_sources & rules.IRRITATION_H_CODES
        if displaced:
            exclamation_sources -= displaced
            notes.append(
                f"{rules.EXCLAMATION_PICTOGRAM} not used for {', '.join(sorted(displaced))}: "
                f"{rules.CORROSION_PICTOGRAM} present ({citation})"
            )

    respiratory = sorted(
        code
        for code in entries
        if code in rules.RESPIRATORY_SENSITISATION_H_CODES
        and rules.HEALTH_HAZARD_PICTOGRAM in entries[code]["pictograms"]
    )
    if respiratory:
        displaced = exclamation_sources & (
            rules.SKIN_SENSITISATION_H_CODES | rules.IRRITATION_H_CODES
        )
        if displaced:
            exclamation_sources -= displaced
            notes.append(
                f"{rules.EXCLAMATION_PICTOGRAM} not used for {', '.join(sorted(displaced))}: "
                f"{rules.HEALTH_HAZARD_PICTOGRAM} present for respiratory sensitisation "
                f"({', '.join(respiratory)}) ({citation})"
            )

    if not exclamation_sources:
        present.discard(rules.EXCLAMATION_PICTOGRAM)
        notes.append(
            f"{rules.EXCLAMATION_PICTOGRAM} omitted: no contributing hazard is left after "
            f"precedence ({citation})"
        )
    return sorted(present), notes


def _precautionary_code_sort_key(code: str) -> tuple[int, str]:
    """Sort P-codes by their first number, so combined codes sit with their group."""
    digits = "".join(ch for ch in code.split("+")[0] if ch.isdigit())
    return (int(digits) if digits else 9999, code)


def _precautionary_statements(
    entries: dict[str, dict[str, Any]],
) -> tuple[list[Statement], list[str]]:
    """Collect the P-statements of every remaining H-code, deduplicated and sorted."""
    dataset = load_ghs_codes()["precautionary_statements"]
    notes: list[str] = []
    wanted: dict[str, None] = {}
    for entry in entries.values():
        for group in entry["precautionary_codes"].values():
            for code in group:
                wanted.setdefault(code, None)

    statements: list[Statement] = []
    for code in sorted(wanted, key=_precautionary_code_sort_key):
        found = dataset.get(code)
        if found is None:
            notes.append(
                f"{code} omitted: the GHS code dataset has no text for it "
                f"(see metadata.unresolved_precautionary_codes)"
            )
            continue
        statements.append(Statement(code=code, text=found["text"]))
    return statements, notes


def build_label(hazards: list[MixtureHazard]) -> tuple[LabelElements, list[str]]:
    """Build the label for a set of mixture hazards, with notes for everything dropped."""
    entries, notes = _collect(hazards)

    kept, redundancy_notes = _apply_statement_redundancy(entries)
    notes.extend(redundancy_notes)

    pictograms, pictogram_notes = _apply_pictogram_precedence(kept)
    notes.extend(pictogram_notes)

    hazard_statements = [
        Statement(code=code, text=kept[code]["text"])
        for code in sorted(kept, key=lambda c: (base_h_code(c), c))
    ]
    precautionary, precautionary_notes = _precautionary_statements(kept)
    notes.extend(precautionary_notes)

    label = LabelElements(
        pictograms=pictograms,
        signal_word=_signal_word(kept),
        hazard_statements=hazard_statements,
        precautionary_statements=precautionary,
    )
    return label, notes


def build_mixture_classification(
    result: ClassificationResult,
) -> tuple[MixtureClassification, list[str]]:
    """Combine the engine's hazards, the label and the data gaps into one result."""
    label, notes = build_label(list(result.hazards))
    classification = MixtureClassification(
        rule_pack=result.rule_pack,
        hazards=list(result.hazards),
        label=label,
        data_gaps=list(result.data_gaps),
    )
    return classification, notes


__all__ = [
    "DataGap",
    "base_h_code",
    "build_label",
    "build_mixture_classification",
    "load_ghs_codes",
    "lookup_hazard_statement",
]
