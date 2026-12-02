"""The checks themselves: structure, rule consistency, cross-section, grounding.

Every check reports and returns; none of them touches the sheet. That is the whole point of
the layer — a verifier that could quietly repair what it found would make the retry loop and
the audit trail meaningless, and a reviewer could no longer tell what the agents actually
produced.
"""

import re
from collections.abc import Iterator, Sequence
from typing import Any

from sds_agent.models import (
    CitedText,
    HazardClass,
    MixtureClassification,
    MixtureInput,
    NotDetermined,
    SafetyDataSheet,
    VerificationIssue,
)
from sds_agent.rule_engine import build_label, load_ghs_codes
from sds_agent.rule_engine import rules as engine_rules
from sds_agent.verification.fields import (
    field_citations,
    field_text,
    field_value,
    is_determined,
    iter_cited_texts,
    iter_prose,
    iter_sections,
    section_fields,
)
from sds_agent.verification.rules import CROSS_SECTION_RULES, CrossSectionRule

H_CODE_IN_TEXT_RE = re.compile(r"\bH\d{3}[A-Za-z]{0,2}\b")
"""An H-code as it would appear in prose, including the CMR effect letters."""

ANNEX_3_CITATION_RE = re.compile(r"^UN GHS Rev\.\d+ Annex 3, ((?:[HP]\d{3})(?:\+[HP]\d{3})*)$")
"""An Annex 3 statement citation, as ``sds_agent.agents.statements`` formats it."""

PURPLE_BOOK_CITATION_RE = re.compile(
    r"^UN GHS Rev\.\d+ "
    r"(?:Annex (?P<annex>\d{1,2}) )?"
    r"(?:§(?P<section>[^,]+)|(?P<table>(?:Table|Figure) [^,]+))"
    r", p\. (?P<pages>\d+(?:-\d+)?)$"
)
"""A citation of a numbered provision, a table or a figure, with its printed page."""

NON_PROVISION_CITATIONS = frozenset(
    {
        "UN GHS Rev.11",
        "EU CLP Annex VI, ATP 23",
    }
)
"""Citations that name a source rather than a provision in it.

Section 15 states the regulatory basis of the classification — the rule pack's standard and
the Annex VI revision used — and neither is a passage with a page number. They are listed
here so the grounding check can tell "names its source" from "cites a provision that does not
exist".
"""


def issue(
    layer: str,
    rule_id: str,
    message: str,
    *,
    section: int | None = None,
    field: str | None = None,
    severity: str = "error",
) -> VerificationIssue:
    """One finding, with everything needed to route and act on it."""
    return VerificationIssue(
        layer=layer,  # type: ignore[arg-type]
        section=section,
        field=field,
        rule_id=rule_id,
        message=message,
        severity=severity,  # type: ignore[arg-type]
    )


# ==========================================================================================
# L0 — structure
# ==========================================================================================


def check_structure(
    sds: SafetyDataSheet, classification: MixtureClassification, mixture: MixtureInput
) -> list[VerificationIssue]:
    """Every section present and coherent, and Section 3 matching the input it came from."""
    issues: list[VerificationIssue] = []

    for number in range(1, 17):
        try:
            sds.section(number)
        except KeyError:
            issues.append(
                issue(
                    "L0",
                    "L0.structure.section_missing",
                    f"section {number} is absent from the document",
                    section=number,
                )
            )

    issues.extend(_check_empty_prose(sds))
    issues.extend(_check_composition(sds, mixture))
    issues.extend(_check_properties(sds))
    return issues


def _check_empty_prose(sds: SafetyDataSheet) -> Iterator[VerificationIssue]:
    """A CitedText must carry text, and a model's prose must carry a citation.

    An empty one is worse than a stated absence: it reads as though the question was answered.

    The citation requirement applies to what a model wrote, not to everything. Some text is
    not a claim about the mixture and has no provision behind it to cite — the product name
    comes from the caller's own input, and Section 15's statement that no regulatory
    inventory was checked is a disclosure about this system rather than a finding about the
    product. An uncited ``llm`` field, on the other hand, is a claim with nothing behind it,
    which the agents are built to prevent, so finding one means something went wrong.
    """
    for number, name, cited in iter_cited_texts(sds):
        if not cited.text.strip():
            yield issue(
                "L0",
                "L0.structure.empty_cited_text",
                "field holds an empty CitedText; a field with nothing to say must be a "
                "stated absence with a reason, not blank prose",
                section=number,
                field=name,
            )
        elif not cited.citations and cited.source_type == "llm":
            yield issue(
                "L0",
                "L0.structure.uncited_llm_claim",
                f"field states {cited.text[:60]!r} with no citation; a model's prose must "
                "cite the provision or statement it rests on",
                section=number,
                field=name,
            )


def _check_composition(sds: SafetyDataSheet, mixture: MixtureInput) -> Iterator[VerificationIssue]:
    """Section 3 must list exactly the input components, at the input concentrations."""
    listed = {entry.iupac_name.strip().casefold(): entry for entry in sds.section_3.components}
    expected = {
        component.iupac_name.strip().casefold(): component for component in mixture.components
    }

    for key, component in expected.items():
        entry = listed.get(key)
        if entry is None:
            yield issue(
                "L0",
                "L0.composition.component_missing",
                f"{component.iupac_name!r} was supplied as a component but is not listed in "
                "Section 3",
                section=3,
                field="components",
            )
            continue
        if entry.concentration_pct != component.concentration_pct:
            yield issue(
                "L0",
                "L0.composition.concentration_mismatch",
                f"{component.iupac_name!r} is listed at {entry.concentration_pct}% but was "
                f"supplied at {component.concentration_pct}%",
                section=3,
                field="components",
            )

    for key, entry in listed.items():
        if key not in expected:
            yield issue(
                "L0",
                "L0.composition.component_unexpected",
                f"Section 3 lists {entry.iupac_name!r}, which was not a supplied component",
                section=3,
                field="components",
            )


def _check_properties(sds: SafetyDataSheet) -> Iterator[VerificationIssue]:
    """Section 9 must not carry a value without a source.

    ``PropertyValue`` enforces this at construction, so reaching here means a sheet was built
    another way — which is exactly what #18 will do.
    """
    for prop in sds.section_9.properties:
        has_value = prop.value is not None or prop.text is not None
        if has_value and prop.source is None:
            yield issue(
                "L0",
                "L0.properties.value_without_source",
                f"property {prop.name!r} gives a value with no source",
                section=9,
                field="properties",
            )
        if not has_value and not prop.not_determined_reason:
            yield issue(
                "L0",
                "L0.properties.empty_without_reason",
                f"property {prop.name!r} has neither a value nor a reason for its absence",
                section=9,
                field="properties",
            )


# ==========================================================================================
# L1 — rule consistency
# ==========================================================================================


def check_rule_consistency(
    sds: SafetyDataSheet, classification: MixtureClassification
) -> list[VerificationIssue]:
    """The label on the sheet must be the label the rule engine produces. Nothing less."""
    issues: list[VerificationIssue] = []
    carried = sds.section_2.classification

    if [h.model_dump() for h in carried.hazards] != [
        h.model_dump() for h in classification.hazards
    ]:
        issues.append(
            issue(
                "L1",
                "L1.classification.hazards_altered",
                "the hazards in Section 2 are not the ones the rule engine assigned; no agent "
                "may add, drop or change a hazard",
                section=2,
                field="classification.hazards",
            )
        )

    expected, _notes = build_label(list(classification.hazards))
    actual = carried.label

    if sorted(actual.pictograms) != sorted(expected.pictograms):
        issues.append(
            issue(
                "L1",
                "L1.label.pictograms_mismatch",
                f"label shows pictograms {sorted(actual.pictograms)} but the label builder "
                f"produces {sorted(expected.pictograms)} for this classification",
                section=2,
                field="classification.label.pictograms",
            )
        )
    if actual.signal_word != expected.signal_word:
        issues.append(
            issue(
                "L1",
                "L1.label.signal_word_mismatch",
                f"label shows signal word {actual.signal_word!r} but the label builder "
                f"produces {expected.signal_word!r}",
                section=2,
                field="classification.label.signal_word",
            )
        )
    issues.extend(
        _compare_statements(
            "hazard_statements",
            actual.hazard_statements,
            expected.hazard_statements,
            "L1.label.hazard_statements_mismatch",
        )
    )
    issues.extend(
        _compare_statements(
            "precautionary_statements",
            actual.precautionary_statements,
            expected.precautionary_statements,
            "L1.label.precautionary_statements_mismatch",
        )
    )

    issues.extend(_check_signal_word_presence(actual, classification))
    issues.extend(_check_pictogram_precedence(actual))
    issues.extend(_check_statement_redundancy(actual))
    issues.extend(_check_precautionary_provenance(actual))
    issues.extend(_check_h_codes_in_prose(sds, classification))
    return issues


def _compare_statements(
    name: str, actual: Sequence[Any], expected: Sequence[Any], rule_id: str
) -> Iterator[VerificationIssue]:
    """Codes and texts must both match what the builder produced."""
    actual_codes = sorted(statement.code for statement in actual)
    expected_codes = sorted(statement.code for statement in expected)
    if actual_codes != expected_codes:
        missing = sorted(set(expected_codes) - set(actual_codes))
        extra = sorted(set(actual_codes) - set(expected_codes))
        detail = []
        if missing:
            detail.append(f"missing {missing}")
        if extra:
            detail.append(f"unexpected {extra}")
        yield issue(
            "L1",
            rule_id,
            f"label {name} do not match the label builder: {'; '.join(detail)}",
            section=2,
            field=f"classification.label.{name}",
        )
        return

    expected_text = {statement.code: statement.text for statement in expected}
    for statement in actual:
        if statement.text != expected_text[statement.code]:
            yield issue(
                "L1",
                rule_id,
                f"{statement.code} text does not match the published wording: "
                f"{statement.text[:60]!r}",
                section=2,
                field=f"classification.label.{name}",
            )


def _check_signal_word_presence(
    label: Any, classification: MixtureClassification
) -> Iterator[VerificationIssue]:
    """A signal word exactly when there is a hazard to signal."""
    if classification.hazards and label.signal_word is None:
        yield issue(
            "L1",
            "L1.label.signal_word_absent",
            f"the mixture is classified for {len(classification.hazards)} hazard(s) but the "
            "label carries no signal word",
            section=2,
            field="classification.label.signal_word",
        )
    if not classification.hazards and label.signal_word is not None:
        yield issue(
            "L1",
            "L1.label.signal_word_unwarranted",
            f"the label carries the signal word {label.signal_word!r} but the mixture is not "
            "classified for any hazard",
            section=2,
            field="classification.label.signal_word",
        )


def _check_pictogram_precedence(label: Any) -> Iterator[VerificationIssue]:
    """GHS precedence: the exclamation mark never sits beside the skull.

    1.4.10.5.3.1 of the Purple Book. The label builder applies this; checking it here catches
    a label assembled some other way.
    """
    pictograms = set(label.pictograms)
    if (
        engine_rules.SKULL_PICTOGRAM in pictograms
        and engine_rules.EXCLAMATION_PICTOGRAM in pictograms
    ):
        yield issue(
            "L1",
            "L1.label.pictogram_precedence",
            f"{engine_rules.EXCLAMATION_PICTOGRAM} must not appear with "
            f"{engine_rules.SKULL_PICTOGRAM} "
            f"({engine_rules.PICTOGRAM_PRECEDENCE_RULE.citation})",
            section=2,
            field="classification.label.pictograms",
        )


def _check_statement_redundancy(label: Any) -> Iterator[VerificationIssue]:
    """A statement a more severe one already covers must not be on the label as well."""
    codes = {statement.code for statement in label.hazard_statements}
    for redundant, covering in engine_rules.REDUNDANT_STATEMENTS.items():
        if redundant in codes and covering in codes:
            yield issue(
                "L1",
                "L1.label.statement_redundancy",
                f"{redundant} is redundant beside {covering} and must be omitted "
                f"({engine_rules.STATEMENT_REDUNDANCY_RULE.citation})",
                section=2,
                field="classification.label.hazard_statements",
            )


def _check_precautionary_provenance(label: Any) -> Iterator[VerificationIssue]:
    """Every P-code on the label must belong to a hazard statement that is also on it.

    A precautionary statement is advice for a specific hazard. One that belongs to no hazard
    the mixture has is advice for a different product.
    """
    dataset = load_ghs_codes()["hazard_statements"]
    permitted: set[str] = set()
    for statement in label.hazard_statements:
        entry = dataset.get(statement.code)
        if entry is None:
            continue
        for group in entry.get("precautionary_codes", {}).values():
            permitted.update(group)

    for statement in label.precautionary_statements:
        if statement.code not in permitted:
            yield issue(
                "L1",
                "L1.label.precautionary_not_warranted",
                f"{statement.code} is on the label but belongs to none of the mixture's "
                f"hazard statements ({sorted(s.code for s in label.hazard_statements)})",
                section=2,
                field="classification.label.precautionary_statements",
            )


def _check_h_codes_in_prose(
    sds: SafetyDataSheet, classification: MixtureClassification
) -> Iterator[VerificationIssue]:
    """An H-code written anywhere in the sheet must be one the engine assigned.

    The prose is the one place a hazard could be asserted without touching a classification
    field, so it is checked as strictly as the label is.
    """
    assigned = {hazard.h_code for hazard in classification.hazards}
    assigned |= {statement.code for statement in classification.label.hazard_statements}
    for number, name, text in iter_prose(sds):
        if number == 2:
            continue  # Section 2 carries the classification itself, checked above.
        for code in sorted(set(H_CODE_IN_TEXT_RE.findall(text))):
            if code not in assigned:
                yield issue(
                    "L1",
                    "L1.prose.h_code_not_classified",
                    f"text mentions {code}, which the rule engine did not assign "
                    f"(assigned: {', '.join(sorted(assigned)) or 'none'})",
                    section=number,
                    field=name,
                )


# ==========================================================================================
# L2 — cross-section consistency
# ==========================================================================================


def check_cross_section(
    sds: SafetyDataSheet,
    classification: MixtureClassification,
    table: Sequence[CrossSectionRule] = CROSS_SECTION_RULES,
) -> list[VerificationIssue]:
    """Apply the cross-section table to one sheet."""
    h_codes = [hazard.h_code for hazard in classification.hazards]
    h_codes += [statement.code for statement in classification.label.hazard_statements]
    hazard_classes: list[HazardClass] = [hazard.hazard_class for hazard in classification.hazards]

    issues: list[VerificationIssue] = []
    for rule in table:
        triggers = rule.triggered_by(h_codes, hazard_classes)
        if not triggers:
            continue
        value = field_value(sds, rule.section, rule.field)
        if not _satisfies(rule, value):
            issues.append(_cross_section_issue(rule, triggers))
    return issues


def _satisfies(rule: CrossSectionRule, value: Any) -> bool:
    """Whether one field meets one rule's requirement."""
    if rule.requirement == "determined":
        return is_determined(value)
    if rule.requirement == "undetermined":
        return not is_determined(value)
    if rule.requirement == "cites_or_mentions":
        if not is_determined(value):
            return False
        citations = " ".join(field_citations(value))
        if any(code in citations for code in rule.cites_any):
            return True
        text = field_text(value).casefold()
        return any(word in text for word in rule.mentions_any)
    return True


def _cross_section_issue(rule: CrossSectionRule, triggers: list[str]) -> VerificationIssue:
    """The finding for one unmet rule, saying what triggered it and what to do."""
    because = (
        "this rule applies to every sheet"
        if triggers == ["always"]
        else f"triggered by {', '.join(triggers)}"
    )
    if rule.requirement == "undetermined":
        action = "this field must be a stated absence"
    elif rule.requirement == "cites_or_mentions":
        action = (
            f"cite {' or '.join(rule.cites_any)} or address {' / '.join(rule.mentions_any[:3])}"
        )
    else:
        action = "this field must say something"
    return issue(
        "L2",
        rule.rule_id,
        f"{rule.reason} ({because}); {action}.",
        section=rule.section,
        field=rule.field,
        severity=rule.severity,
    )


# ==========================================================================================
# L3 — grounding
# ==========================================================================================


def check_grounding(sds: SafetyDataSheet, *, retriever: Any = None) -> list[VerificationIssue]:
    """Every citation must resolve to something that exists.

    Annex 3 citations are checked against the statement dataset. Purple Book citations are
    checked against the built index, when there is one: the index is produced locally and
    git-ignored, so its absence is reported once as a warning rather than mistaken for a
    sheet full of bad citations.
    """
    issues: list[VerificationIssue] = []
    codes = load_ghs_codes()
    known_statements = set(codes["hazard_statements"]) | set(codes["precautionary_statements"])

    purple_book_seen = False
    for number, name, cited in iter_cited_texts(sds):
        for citation in cited.citations:
            if citation in NON_PROVISION_CITATIONS:
                continue
            annex_3 = ANNEX_3_CITATION_RE.match(citation)
            if annex_3 is not None:
                issues.extend(
                    _check_statement_citation(
                        number, name, citation, annex_3.group(1), known_statements
                    )
                )
                continue
            provision = PURPLE_BOOK_CITATION_RE.match(citation)
            if provision is None:
                issues.append(
                    issue(
                        "L3",
                        "L3.citation.unparseable",
                        f"citation {citation!r} is not in a recognised form; a provision reads "
                        '"UN GHS Rev.11 §3.2.3.3, p. 135" and a statement '
                        '"UN GHS Rev.11 Annex 3, P280"',
                        section=number,
                        field=name,
                    )
                )
                continue
            purple_book_seen = True
            if retriever is not None:
                issues.extend(
                    _check_provision_citation(number, name, citation, provision, retriever)
                )

    if purple_book_seen and retriever is None:
        issues.append(
            issue(
                "L3",
                "L3.index.unavailable",
                "Purple Book citations could not be verified because the retrieval index is "
                "not built; run scripts/build_rag_index.py to check them",
                severity="warning",
            )
        )
    return issues


def _check_statement_citation(
    number: int, name: str, citation: str, codes: str, known: set[str]
) -> Iterator[VerificationIssue]:
    """An Annex 3 citation must name statement codes that exist."""
    for code in codes.split("+"):
        if code not in known:
            yield issue(
                "L3",
                "L3.citation.unknown_statement_code",
                f"citation {citation!r} names {code}, which is not a GHS statement code",
                section=number,
                field=name,
            )


def _check_provision_citation(
    number: int, name: str, citation: str, match: re.Match[str], retriever: Any
) -> Iterator[VerificationIssue]:
    """A provision citation must name a section the index holds, on a page it is printed on.

    The page is checked against **every** chunk of that section, and as a span of pages rather
    than as a label. A provision longer than the chunk budget, and a table continued over a
    page break, are several chunks with one section id and one page range each — ``Table
    3.4.8`` is pages 189, 190 and 191-195 — so the page a citation gives is whichever page of
    the provision the agent happened to read. Page 193 is on that table; the label ``"193"``
    equals none of those three strings. Comparing labels therefore failed correct citations
    twice over: for every chunk but the first, and for every page inside a multi-page chunk.

    The rule is containment. A cited page passes when it falls inside the span of any one
    chunk; a cited range passes when it lies inside a single chunk's span, because a range
    straddling two chunks claims the pages between them too, and nothing in the index says the
    provision is printed there.

    Nothing is weakened. A page the index does not print this provision on — before the first
    chunk, after the last, or in a gap between them — matches no span and is still an error.
    """
    section_id = (match.group("section") or match.group("table") or "").strip()
    annex = match.group("annex")
    chunks = retriever.get_sections(section_id, annex=int(annex) if annex else None)
    if not chunks:
        yield issue(
            "L3",
            "L3.citation.unknown_section",
            f"citation {citation!r} names {section_id!r}, which is not in the Purple Book index",
            section=number,
            field=name,
        )
        return

    cited = match.group("pages")
    printed = list(dict.fromkeys(chunk.pages for chunk in chunks))
    spans = [span for label in printed if (span := page_span(label)) is not None]
    wanted = page_span(cited)

    # A page label that is not a number or a range is reported, never stepped over. The
    # citation pattern only matches digits, so this is the index's side of the comparison:
    # a chunk whose pages cannot be read cannot confirm a citation, and silently passing the
    # citation would turn an unreadable index into a verified claim.
    if wanted is None:
        yield issue(
            "L3",
            "L3.citation.page_mismatch",
            f"citation {citation!r} gives page {cited!r}, which is not a page number or a "
            "page range",
            section=number,
            field=name,
        )
        return
    if not spans:
        yield issue(
            "L3",
            "L3.citation.page_mismatch",
            f"citation {citation!r} gives page {cited} and the index records no readable page "
            f"for {section_id} ({', '.join(repr(label) for label in printed)}), so the page "
            "could not be confirmed",
            section=number,
            field=name,
        )
        return

    if not any(start <= wanted[0] and wanted[1] <= end for start, end in spans):
        yield issue(
            "L3",
            "L3.citation.page_mismatch",
            f"citation {citation!r} gives page {cited} but {section_id} is printed on "
            f"{_printed_pages(printed)}",
            section=number,
            field=name,
        )


PAGE_LABEL_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
"""A page label as a citation and a chunk both write it: ``135`` or ``191-195``."""


def page_span(label: str) -> tuple[int, int] | None:
    """One page label as the inclusive span of printed pages it covers.

    ``"135"`` covers page 135 alone, ``"191-195"`` covers 191 to 195 inclusive. None means the
    label is not a page number or range — which the caller reports rather than ignores, since
    a page nobody can read is not a page a citation has been checked against.
    """
    found = PAGE_LABEL_RE.match(label.strip())
    if found is None:
        return None
    start = int(found.group(1))
    end = int(found.group(2) or start)
    return (start, end) if start <= end else None


def _printed_pages(printed: list[str]) -> str:
    """The pages a provision is printed on, as the message names them."""
    if len(printed) == 1:
        return f"page {printed[0]}"
    return f"pages {', '.join(printed)}"


# ==========================================================================================
# Reporting helpers
# ==========================================================================================


def undetermined_fields(sds: SafetyDataSheet) -> dict[int, list[str]]:
    """Which fields each section leaves undetermined, for the auditor's completeness report."""
    found: dict[int, list[str]] = {}
    for number, section in iter_sections(sds):
        for name, value in section_fields(section).items():
            if isinstance(value, NotDetermined):
                found.setdefault(number, []).append(name)
    return found


def duplicate_prose(sds: SafetyDataSheet) -> dict[str, list[str]]:
    """Identical prose appearing in more than one place, keyed by the text.

    Repetition across sections usually means a field was filled with whatever was at hand
    rather than with an answer to its own question.
    """
    seen: dict[str, list[str]] = {}
    for number, name, cited in iter_cited_texts(sds):
        if isinstance(cited, CitedText):
            key = " ".join(cited.text.split()).casefold()
            seen.setdefault(key, []).append(f"{number}.{name}")
    return {text: places for text, places in seen.items() if len(places) > 1}
