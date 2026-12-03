"""The Markdown output: a PDF-ready safety data sheet.

Plain Markdown and nothing else — no raw HTML, no extension a converter has to be configured
for — so ``pandoc sheet.md -o sheet.pdf`` is the whole pipeline and this project adds no PDF
dependency of its own.

Three things make the document readable on paper, which is where a safety data sheet is
actually used:

* the status banner is the first thing under the title, with every reason for it, because a
  sheet that still needs review must not be mistaken for one that does not;
* citations are footnotes, so a sentence reads as a sentence and the provision it rests on is
  still one glance away;
* the appendices carry the working — every hazard's derivation, every data gap, every
  verification layer's findings — so a reviewer can check a classification without this
  system.
"""

from typing import Any

from sds_agent.models import (
    CitedText,
    CompositionEntry,
    ExposureLimit,
    NotDetermined,
    PropertyValue,
    SafetyDataSheet,
    VerificationIssue,
)
from sds_agent.render.document import ANNEX_VI_VERSION, GHS_VERSION, RenderedRun
from sds_agent.verification.verifier import LAYER_ORDER

SECTION_TITLES: dict[int, str] = {
    1: "Identification",
    2: "Hazard identification",
    3: "Composition / information on ingredients",
    4: "First-aid measures",
    5: "Fire-fighting measures",
    6: "Accidental release measures",
    7: "Handling and storage",
    8: "Exposure controls / personal protection",
    9: "Physical and chemical properties",
    10: "Stability and reactivity",
    11: "Toxicological information",
    12: "Ecological information",
    13: "Disposal considerations",
    14: "Transport information",
    15: "Regulatory information",
    16: "Other information",
}
"""The sixteen headings of UN GHS Annex 4, in its order."""

LAYER_NAMES: dict[str, str] = {
    "L0": "L0 — schema and structure",
    "L1": "L1 — rule consistency",
    "L2": "L2 — cross-section consistency",
    "L3": "L3 — citation grounding",
    "L4": "L4 — independent auditor",
    "L5": "L5 — final compliance",
}


class Footnotes:
    """Citations, numbered in the order they first appear.

    One registry for the whole document, so the same provision cited in Sections 4 and 7 is
    one footnote rather than two, and the reader can see that both rest on the same text.
    """

    def __init__(self) -> None:
        self._numbers: dict[str, int] = {}

    def mark(self, citations: list[str]) -> str:
        """The footnote markers for one field's citations, ready to append to a sentence."""
        marks = []
        for citation in citations:
            if citation not in self._numbers:
                self._numbers[citation] = len(self._numbers) + 1
            marks.append(f"[^{self._numbers[citation]}]")
        return "".join(marks)

    def definitions(self) -> list[str]:
        """The footnote definitions, in number order."""
        return [
            f"[^{number}]: {citation}"
            for citation, number in sorted(self._numbers.items(), key=lambda item: item[1])
        ]


def sds_markdown(run: RenderedRun) -> str:
    """The whole document as Markdown."""
    notes = Footnotes()
    blocks = [
        _header(run),
        *(_section(run.sds, number, notes) for number in range(1, 17)),
        _appendix_a(run),
        _appendix_b(run),
        _appendix_c(run),
    ]
    definitions = notes.definitions()
    if definitions:
        blocks.append("## Citations\n\n" + "\n".join(definitions))
    return "\n\n".join(block.rstrip() for block in blocks if block.strip()) + "\n"


# ==========================================================================================
# Header
# ==========================================================================================


DIRTY_NOTES: dict[bool | None, str] = {
    True: "uncommitted changes",
    False: "clean",
    None: "no git checkout",
}
"""How the working tree's state reads beside the commit.

Three states, not two. "Clean" and "could not be established" are different facts about a
document's reproducibility, and collapsing them would let an unanswerable question read as a
reassuring answer.
"""


def commit_note(commit: str, dirty: bool | None) -> str:
    """The commit and what the working tree looked like when the run started.

    The commit alone overstates what it identifies: a document generated from an edited tree
    cannot be reproduced from that commit, and a reader has no way to tell from the sha.
    """
    return f"{commit} ({DIRTY_NOTES[dirty]})"


INCOMPLETE_TAIL = (
    "so they contributed nothing to the classification in Section 2. Treat the hazards shown "
    "as incomplete."
)
"""The consequence every component warning shares, written once."""


def component_warnings(compliance: Any) -> list[str]:
    """One banner line per way a component can have counted for nothing.

    Three lines rather than one, because the remedies differ: a name the resolver knows, a
    concentration, or a source for the claim that the substance has no hazards.
    """
    lines = []
    if compliance.unidentified_components:
        lines.append(
            "- **Unidentified component(s): "
            + ", ".join(compliance.unidentified_components)
            + f".** No hazard data was resolved for these, {INCOMPLETE_TAIL}"
        )
    if compliance.components_without_concentration:
        lines.append(
            "- **Component(s) with no concentration: "
            + ", ".join(compliance.components_without_concentration)
            + ".** Every mixture rule works on concentrations, so these were excluded from "
            + f"all of them and {INCOMPLETE_TAIL}"
        )
    if compliance.components_without_hazard_data:
        lines.append(
            "- **No hazard classification found for: "
            + ", ".join(compliance.components_without_hazard_data)
            + ".** These were identified but carry no classification from any source, "
            + f"{INCOMPLETE_TAIL}"
        )
    return lines


def passed_banner(not_determined: int) -> str:
    """The banner for a document that passed every check.

    Passing is a statement about what was checked, not about what is in the sheet. A document
    whose Section 9 is seventeen stated absences has nothing *wrong* with it and is still not
    a safety data sheet anyone can issue, so the banner says both and the reader is not left
    to infer the second from the first.
    """
    if not_determined == 0:
        return "**VERIFICATION PASSED**"
    return (
        f"**VERIFICATION PASSED** — {not_determined} field(s) not determined; not a complete "
        "SDS until they are filled (see Appendix C)."
    )


def retry_note(retries: dict[str, int]) -> str:
    """How many attempts each agent needed, for the header.

    Said even when the answer is none: "no retries" is information about the run, and a header
    that mentioned retries only when they happened would leave a reader unsure whether the
    absence meant none or meant unrecorded.
    """
    if not retries:
        return "none — every section was accepted on the first attempt"
    parts = ", ".join(f"{name} retried {count}×" for name, count in sorted(retries.items()))
    return f"{parts} (a retry follows a failed verification check, and is bounded)"


TEMPLATE_WRITER = "template"
"""The provenance of prose the rule engine's own statements produced."""


def provenance_summary(models: dict[str, str]) -> str:
    """One line saying who wrote the prose: "3 by gemini (key 1), 1 templated".

    Built from the manifest's own ``models`` map, so the sheet, the JSON and the UI cannot
    disagree about it — all three call this with the same dict.

    Templated groups are named last and never folded into a total, because "an LLM wrote
    this document" and "the rule engine's statements wrote part of it" are different claims
    about the same sheet, and the second is the one a reader must not have to infer.
    """
    counts: dict[str, int] = {}
    for value in models.values():
        writer = str(value).split("/", 1)[0].strip()
        counts[writer] = counts.get(writer, 0) + 1
    templated = counts.pop(TEMPLATE_WRITER, 0)
    parts = [f"{count} by {writer}" for writer, count in sorted(counts.items())]
    if templated:
        parts.append(f"{templated} templated")
    if not parts:
        return "no section group recorded a writer"
    line = ", ".join(parts)
    if templated:
        line += " — templated prose comes from the statements the rule engine selected, "
        line += "not from a model"
    return line


def _header(run: RenderedRun) -> str:
    """Title, status banner and what produced the document."""
    manifest = run.manifest()
    banner = ["# Safety Data Sheet — " + run.product_name, ""]
    if run.status == "approved":
        banner.append(passed_banner(run.not_determined_count))
    else:
        banner.append(
            "**Status: NEEDS REVIEW** — this document must be read by a competent person "
            "before it is issued, for the following reasons:"
        )
        banner.append("")
        # These come first, and are named in the banner rather than left to a reason further
        # down. A component that counted for nothing means the hazards below may be missing
        # one, and that is the one thing a reader must not take on trust from this document.
        banner.extend(component_warnings(run.compliance))
        banner.extend(f"- {reason}" for reason in run.compliance.reasons)
    banner.extend(
        [
            "",
            "**This run**",
            "",
            f"- **Mode:** {run.mode}"
            + (
                f" ({', '.join(f'{k}: {v}' for k, v in sorted(run.models.items()))})"
                if run.models
                else ""
            ),
            # A run rescued by the templated re-run says so here instead of listing writers.
            # "3 templated" would be true and would not be the point: a reader needs to know
            # that this sheet was meant to have model-written prose and has not got it.
            f"- **Prose:** {run.prose_fallback}"
            if run.prose_fallback
            else f"- **Prose written by:** {provenance_summary(run.models)}",
            f"- **Grounding:** {manifest['grounding']}",
            f"- **Retries:** {retry_note(manifest['retries'])}",
            f"- **Rule pack:** {manifest['rule_pack']}",
            f"- **Data versions:** EU CLP Annex VI {ANNEX_VI_VERSION}; {GHS_VERSION}; "
            f"code {commit_note(manifest['data_versions']['git_commit'], run.dirty)}",
            f"- **Run:** {manifest['run_id']} at {manifest['created_at']}",
            f"- **Input digest:** `{manifest['input_sha256']}`",
            f"- **Substance data:** {manifest['substance_snapshot_id']}",
            "",
            "This document was generated from the components and concentrations supplied. "
            "The classification is deterministic; the narrative sections are drafted from the "
            "cited provisions.",
        ]
    )
    return "\n".join(banner)


# ==========================================================================================
# The sixteen sections
# ==========================================================================================


def _section(sds: SafetyDataSheet, number: int, notes: Footnotes) -> str:
    """One numbered section."""
    section = sds.section(number)
    status = sds.section_status.get(number)
    heading = f"## Section {number} — {SECTION_TITLES[number]}"
    if status == "needs_review":
        heading += " *(needs review)*"
    body = _special_section(sds, number, notes)
    if body is None:
        body = "\n".join(
            _field_lines(name, getattr(section, name), notes) for name in type(section).model_fields
        )
    return f"{heading}\n\n{body}"


def _special_section(sds: SafetyDataSheet, number: int, notes: Footnotes) -> str | None:
    """The sections that are not a list of prose fields, or None for the ones that are."""
    if number == 2:
        return _hazard_identification(sds, notes)
    if number == 3:
        return _composition(sds.section_3.components)
    if number == 8:
        return _exposure_controls(sds, notes)
    if number == 9:
        return _properties(sds.section_9.properties)
    if number == 11:
        return _toxicological(sds, notes)
    if number == 16:
        return _other_info(sds)
    return None


def _hazard_identification(sds: SafetyDataSheet, notes: Footnotes) -> str:
    """Section 2: the classification, the label, and nothing added to either."""
    section = sds.section_2
    classification = section.classification
    label = classification.label
    lines = ["### Classification of the mixture", ""]
    if classification.hazards:
        lines.append("| Hazard class | Category | H-code |")
        lines.append("| --- | --- | --- |")
        for hazard in classification.hazards:
            lines.append(
                f"| {hazard.hazard_class.value.replace('_', ' ')} | {hazard.category} | "
                f"{hazard.h_code} |"
            )
    else:
        lines.append("The mixture is not classified for any hazard class.")

    lines.extend(["", "### Label elements", ""])
    lines.append(f"- **Signal word:** {label.signal_word or 'none'}")
    lines.append(f"- **Pictograms:** {', '.join(label.pictograms) or 'none'}")
    lines.extend(["", "**Hazard statements**", ""])
    lines.extend(
        [f"- {statement.code} — {statement.text}" for statement in label.hazard_statements]
        or ["- none"]
    )
    lines.extend(["", "**Precautionary statements**", ""])
    lines.extend(
        [f"- {statement.code} — {statement.text}" for statement in label.precautionary_statements]
        or ["- none"]
    )

    if section.label_notes:
        lines.extend(["", "**Label notes**", ""])
        lines.extend(f"- {note}" for note in section.label_notes)
    if section.other_hazards:
        lines.extend(["", "**Other hazards**", ""])
        lines.extend(
            f"- {hazard.text}{notes.mark(hazard.citations)}" for hazard in section.other_hazards
        )
    lines.extend(
        [
            "",
            "Hazard derivations, with the inputs and the margin to each threshold, are in "
            "Appendix A.",
        ]
    )
    return "\n".join(lines)


def _composition(components: list[CompositionEntry]) -> str:
    """Section 3: one row per component."""
    if not components:
        return "No components were supplied."
    lines = [
        "| Component | IUPAC name | CAS | Concentration (% w/w) | Component H-codes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in components:
        concentration = (
            f"{entry.concentration_pct:g}" if entry.concentration_pct is not None else "not stated"
        )
        lines.append(
            f"| {entry.display_name} | {entry.iupac_name} | {entry.cas or 'not resolved'} | "
            f"{concentration} | {', '.join(entry.h_codes) or 'none'} |"
        )
    lines.append("")
    lines.append(
        "Component H-codes are each substance's own harmonised classification, which is not "
        "the mixture's: the mixture's classification is in Section 2."
    )
    return "\n".join(lines)


def _exposure_controls(sds: SafetyDataSheet, notes: Footnotes) -> str:
    """Section 8: the control parameters as a table, then the protection fields."""
    section = sds.section_8
    lines = ["### Control parameters", ""]
    limits = section.control_parameters
    if isinstance(limits, NotDetermined):
        lines.append(f"*{limits.reason}*")
    elif not limits:
        lines.append("*Not determined — no occupational exposure limit was found.*")
    else:
        lines.append("| Component | Type | Value | Unit | Basis | Source |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        lines.extend(_limit_row(limit) for limit in limits)
    lines.extend(["", "### Exposure controls", ""])
    lines.extend(
        _field_lines(name, getattr(section, name), notes)
        for name in type(section).model_fields
        if name != "control_parameters"
    )
    return "\n".join(lines)


def _limit_row(limit: ExposureLimit) -> str:
    """One exposure limit as a table row."""
    source = limit.source.reference if limit.source is not None else "no source"
    return (
        f"| {limit.component} | {limit.limit_type} | "
        f"{limit.value if limit.value is not None else 'not determined'} | "
        f"{limit.unit or '—'} | {limit.basis or '—'} | {source} |"
    )


def _properties(properties: list[PropertyValue]) -> str:
    """Section 9: one row per property, with its source or the reason it has none."""
    if not properties:
        return "*Not determined — no physical or chemical property was established.*"
    lines = ["| Property | Value | Source |", "| --- | --- | --- |"]
    for prop in properties:
        if prop.value is not None:
            value = f"{prop.value:g}" + (f" {prop.unit}" if prop.unit else "")
        elif prop.text:
            value = prop.text
        else:
            value = f"*{prop.not_determined_reason}*"
        source = prop.source.reference if prop.source is not None else "—"
        lines.append(f"| {prop.name} | {value} | {source} |")
    return "\n".join(lines)


def _toxicological(sds: SafetyDataSheet, notes: Footnotes) -> str:
    """Section 11: the summaries, then the numerical measures the engine computed."""
    section = sds.section_11
    lines: list[str] = []
    if section.summaries:
        lines.extend(
            f"- {summary.text}{notes.mark(summary.citations)}" for summary in section.summaries
        )
    else:
        lines.append("*Not determined — no toxicological summary was written.*")
    lines.extend(["", "**Numerical measures of toxicity**", ""])
    lines.extend(
        [f"- {estimate}" for estimate in section.acute_toxicity_estimates]
        or [
            "- *Not determined — the mixture is not classified for acute toxicity, so no "
            "acute toxicity estimate was computed.*"
        ]
    )
    return "\n".join(lines)


def _other_info(sds: SafetyDataSheet) -> str:
    """Section 16: the revision, the sources, the abbreviations and the disclaimer."""
    section = sds.section_16
    revision = section.revision_date.isoformat() if section.revision_date else "not stated"
    lines = [
        f"- **Revision date:** {revision}",
        "",
        "**Data sources**",
        "",
    ]
    lines.extend([f"- {source}" for source in section.data_sources] or ["- none recorded"])
    lines.extend(["", "**Abbreviations**", ""])
    lines.extend(
        [f"- {abbreviation}" for abbreviation in section.abbreviations] or ["- none recorded"]
    )
    if section.disclaimer:
        lines.extend(["", f"*{section.disclaimer}*"])
    return "\n".join(lines)


def _field_lines(name: str, value: Any, notes: Footnotes) -> str:
    """One field of a prose section, as a labelled bullet."""
    return f"- **{_label(name)}:** {_render(value, notes)}"


def _label(name: str) -> str:
    """A field name as a heading a reader would recognise."""
    return name.replace("_", " ").capitalize()


def _render(value: Any, notes: Footnotes) -> str:
    """One field's value, with its citations as footnote markers."""
    if isinstance(value, CitedText):
        return f"{value.text}{notes.mark(value.citations)}"
    if isinstance(value, NotDetermined):
        return f"*{value.reason}*"
    if isinstance(value, list):
        if not value:
            return "*none*"
        return "; ".join(_render(item, notes) for item in value)
    if value is None:
        return "*not stated*"
    return str(value)


# ==========================================================================================
# Appendices
# ==========================================================================================


MARGIN_UNITS: dict[str, str] = {
    "percent_of_threshold": "% of threshold",
    "percentage_points": "percentage points",
    "percent_of_estimate": "% above the computed ATE_mix",
}
"""How each margin unit reads in the document.

``Derivation.margin_pct`` held two units under one name until #41, which is why Appendix A
used to carry a paragraph explaining both readings and printing the number bare. The unit
now travels with the number, so the number can simply be read.
"""


def margin_text(margin: float | None, unit: str) -> str:
    """One margin as Appendix A prints it, with the unit it is measured in."""
    if margin is None:
        return "not applicable to this rule"
    suffix = MARGIN_UNITS.get(unit)
    if suffix is None:  # pragma: no cover - a new unit must be given its wording
        return f"{margin:+g} ({unit})"
    return f"{margin:+g} {suffix}"


def _appendix_a(run: RenderedRun) -> str:
    """Appendix A: why each hazard was assigned."""
    lines = [
        '## Appendix A — "Why?" hazard derivations',
        "",
        "One entry per classified hazard: the rule that assigned it, the component inputs it "
        "was computed from, the computation itself, the provision behind the rule, and how "
        "far the result sits from the threshold that decided it. Each margin carries its own "
        "unit. A positive margin means the classification is held with room to spare; a small "
        "one means a modest reformulation could change it.",
    ]
    if not run.classification.hazards:
        lines.extend(["", "The mixture is not classified for any hazard, so nothing was derived."])
        return "\n".join(lines)

    for hazard in run.classification.hazards:
        derivation = hazard.derivation
        margin = margin_text(derivation.margin_pct, derivation.margin_unit)
        lines.extend(
            [
                "",
                f"### {hazard.h_code} — {hazard.hazard_class.value.replace('_', ' ')}, "
                f"Category {hazard.category}",
                "",
                f"- **Rule:** `{derivation.rule_id}`",
                f"- **Computation:** {derivation.computation}",
                f"- **Margin to threshold:** {margin}",
                f"- **Confidence:** {hazard.confidence}",
                f"- **Citation:** {derivation.citation}",
                "",
                "| Component | Category | Concentration (% w/w) | Value | Note |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in derivation.inputs:
            lines.append(
                f"| {item.component} | {item.category or '—'} | "
                f"{item.concentration_pct if item.concentration_pct is not None else '—'} | "
                f"{item.value if item.value is not None else '—'} | {item.note or '—'} |"
            )
    return "\n".join(lines)


def _appendix_b(run: RenderedRun) -> str:
    """Appendix B: everything the system does not know."""
    gaps = run.data_gaps()
    lines = [
        "## Appendix B — Data gaps",
        "",
        "What is missing, what it costs the classification, and how to close it. Nothing in "
        "this document was guessed to fill one of these.",
    ]
    if not gaps:
        lines.extend(["", "No data gap was recorded for this mixture."])
        return "\n".join(lines)
    lines.extend(
        [
            "",
            "| Field | Component | Raised by | Impact | Recommendation |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for gap in gaps:
        lines.append(
            f"| {gap['field']} | {gap['component'] or '—'} | {gap['raised_by']} | "
            f"{gap['impact']} | {gap['recommendation']} |"
        )
    return "\n".join(lines)


def _appendix_c(run: RenderedRun) -> str:
    """Appendix C: the verification report, layer by layer."""
    compliance = run.compliance
    lines = [
        "## Appendix C — Verification report (L0–L5)",
        "",
        f"**Final status: {compliance.status.replace('_', ' ').upper()}**",
        "",
        "### L5 compliance checks",
        "",
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for check in compliance.checks:
        lines.append(
            f"| `{check.id}` | {'passed' if check.passed else '**failed**'} | "
            f"{_cell(check.detail)} |"
        )
    absences = run.not_determined
    lines.extend(
        [
            "",
            f"- **Fields not determined: {run.not_determined_count}** across "
            f"{len(absences)} section(s) — "
            + (
                ", ".join(f"§{number}: {len(names)}" for number, names in sorted(absences.items()))
                or "none"
            )
            + ". Each one states its own reason in the section it belongs to. Verification "
            "passing means no check found an error, not that the sheet is complete or "
            "correct.",
            f"- Auditor (L4): {len(compliance.blocking_audit_findings)} blocking finding(s), "
            f"{len(compliance.advisory_audit_findings)} advisory. A blocking finding holds the "
            "document at NEEDS REVIEW; an advisory one is reported below and does not.",
            f"- {compliance.llm_review}",
        ]
    )
    for note in compliance.llm_notes:
        lines.append(f"- Review note (advisory): {note}")

    if compliance.needs_review_sections:
        lines.extend(["", "### Sections needing review", ""])
        for number, reasons in sorted(compliance.needs_review_sections.items()):
            lines.append(f"- **Section {number}:**")
            lines.extend(f"    - {reason}" for reason in reasons)

    lines.extend(["", "### Findings by layer", ""])
    grouped: dict[str, list[VerificationIssue]] = {}
    for one in run.issues:
        grouped.setdefault(one.layer, []).append(one)
    for layer in LAYER_ORDER:
        found = grouped.get(layer, [])
        lines.append(f"**{LAYER_NAMES.get(layer, layer)}** — {len(found)} finding(s)")
        lines.append("")
        if not found:
            lines.extend(["- nothing to report", ""])
            continue
        for one in found:
            where = f"section {one.section}" if one.section is not None else "document"
            if one.field:
                where += f", `{one.field}`"
            lines.append(f"- [{one.severity}] `{one.rule_id}` ({where}) — {one.message}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _cell(text: str) -> str:
    """Text safe to put in a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")
