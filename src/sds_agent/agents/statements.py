"""The GHS statements the rule engine selected, grouped for the sections that need them.

A precautionary statement is already written prose, chosen by rule, with an Annex 3 code that
cites itself. That is what makes the template provider possible: the P-statements for a
classification are a usable safety data sheet without any model writing a word.

The grouping below is the one Annex 3 itself uses — ``prevention``, ``response``, ``storage``,
``disposal`` — read from the statement table rather than inferred from the code number, with
the numeric range used only as a fallback for a code the table does not group.
"""

import re

from sds_agent.models import LabelElements, MixtureClassification, Statement
from sds_agent.rule_engine import load_ghs_codes

ANNEX_3_CITATION = "UN GHS Rev.11 Annex 3, {code}"
"""How a precautionary statement cites itself."""

P_CODE_RE = re.compile(r"^P\d{3}(?:\s*\+\s*P\d{3})*$")
"""A precautionary code, including combinations such as ``P305+P351+P338``."""

H_CODE_RE = re.compile(r"^H\d{3}(?:\s*\+\s*H\d{3})*$")
"""A hazard statement code. Annex 3 Section 1 lists these, so they cite the same annex.

A3.1.1.2 of the parsed document: "This section contains the recommended codes assigned to each
of the hazard statements" — the annex carries both kinds of statement, not only precautionary
ones.
"""

FIRST_AID_PREFIXES = ("P30", "P31", "P32", "P33", "P34", "P35", "P36")
"""Response codes that are first-aid instructions rather than fire or spill ones."""

FIRE_PREFIXES = ("P37",)
"""Response codes about fire fighting."""

SPILL_CODES = ("P390", "P391")
"""Response codes about a release: absorb a spillage, collect it."""


def statement_citation(code: str) -> str:
    """The Annex 3 citation for one statement code."""
    return ANNEX_3_CITATION.format(code=code)


def precautionary_group(code: str) -> str:
    """Which Annex 3 group a precautionary code belongs to.

    Read from the statement table. A combination code such as ``P305+P351+P338`` is grouped by
    its first component, which is how Annex 3 lists it.
    """
    table = load_ghs_codes().get("precautionary_statements", {})
    entry = table.get(code)
    if isinstance(entry, dict) and entry.get("group"):
        return str(entry["group"])
    head = code.split("+")[0].strip()
    entry = table.get(head)
    if isinstance(entry, dict) and entry.get("group"):
        return str(entry["group"])
    # Fallback for a code the table does not group: Annex 3 numbers the groups in hundreds.
    digits = re.sub(r"\D", "", head)
    if digits.startswith("2"):
        return "prevention"
    if digits.startswith("3"):
        return "response"
    if digits.startswith("4"):
        return "storage"
    if digits.startswith("5"):
        return "disposal"
    return "general"


def grouped_statements(label: LabelElements) -> dict[str, list[Statement]]:
    """The label's precautionary statements, by Annex 3 group."""
    grouped: dict[str, list[Statement]] = {}
    for statement in label.precautionary_statements:
        grouped.setdefault(precautionary_group(statement.code), []).append(statement)
    return grouped


def _codes(statements: list[Statement], prefixes: tuple[str, ...]) -> list[Statement]:
    """Statements whose code starts with one of the prefixes."""
    return [
        statement
        for statement in statements
        if statement.code.replace(" ", "").startswith(prefixes)
    ]


def first_aid_statements(label: LabelElements) -> list[Statement]:
    """Response statements that tell a responder what to do to a person."""
    response = grouped_statements(label).get("response", [])
    return [
        statement
        for statement in response
        if statement.code.replace(" ", "").startswith(FIRST_AID_PREFIXES)
        and statement.code not in SPILL_CODES
    ]


def fire_statements(label: LabelElements) -> list[Statement]:
    """Response statements about fighting a fire."""
    return _codes(grouped_statements(label).get("response", []), FIRE_PREFIXES)


def spill_statements(label: LabelElements) -> list[Statement]:
    """Response statements about containing a release."""
    response = grouped_statements(label).get("response", [])
    return [statement for statement in response if statement.code in SPILL_CODES]


def prevention_statements(label: LabelElements) -> list[Statement]:
    """Statements about avoiding exposure in the first place."""
    return grouped_statements(label).get("prevention", [])


def storage_statements(label: LabelElements) -> list[Statement]:
    """Statements about how the product must be stored."""
    return grouped_statements(label).get("storage", [])


def disposal_statements(label: LabelElements) -> list[Statement]:
    """Statements about disposing of the product and its container."""
    return grouped_statements(label).get("disposal", [])


def allowed_statement_citations(classification: MixtureClassification) -> set[str]:
    """Every Annex 3 citation the prose may use for this classification.

    Only the statements the rule engine actually selected, hazard and precautionary alike:
    citing a statement that is not on the label would be citing advice, or a hazard, that this
    mixture does not have.
    """
    label = classification.label
    return {
        statement_citation(statement.code)
        for statement in (*label.precautionary_statements, *label.hazard_statements)
    }


def hazard_statement_text(classification: MixtureClassification) -> list[str]:
    """The label's hazard statements as ``H315 — Causes skin irritation``."""
    return [
        f"{statement.code} — {statement.text}"
        for statement in classification.label.hazard_statements
    ]
