"""What an agent is told about the mixture before it writes anything.

Everything in here is already decided: the hazards come from the rule engine, the label from
the label builder, the components from the data layer. The context is a briefing, not a
question — the model's job is to turn settled facts into the prose an SDS section needs, and
anything it would have to invent is listed as a data gap instead.
"""

from dataclasses import dataclass

from sds_agent.agents.statements import grouped_statements
from sds_agent.models import (
    MixtureClassification,
    MixtureInput,
    SubstanceRecord,
)

NO_HAZARDS = "The mixture is not classified for any hazard class."


@dataclass
class MixtureContext:
    """The briefing, rendered once and reused across an agent's retries."""

    classification: MixtureClassification
    mixture: MixtureInput
    substances: dict[str, SubstanceRecord]

    def hazard_lines(self) -> list[str]:
        """One line per classified hazard: class, category, H-code and its text."""
        texts = {
            statement.code: statement.text
            for statement in self.classification.label.hazard_statements
        }
        lines = []
        for hazard in self.classification.hazards:
            text = texts.get(hazard.h_code, "")
            suffix = f" — {text}" if text else ""
            lines.append(
                f"{hazard.hazard_class.value}, Category {hazard.category}, {hazard.h_code}{suffix}"
            )
        return lines or [NO_HAZARDS]

    def label_lines(self) -> list[str]:
        """The label as the reader of a container would see it."""
        label = self.classification.label
        lines = [
            f"Signal word: {label.signal_word or 'none'}",
            f"Pictograms: {', '.join(label.pictograms) or 'none'}",
        ]
        for group, statements in sorted(grouped_statements(label).items()):
            rendered = "; ".join(f"{statement.code} — {statement.text}" for statement in statements)
            lines.append(f"Precautionary ({group}): {rendered}")
        return lines

    def component_lines(self) -> list[str]:
        """One line per component: what it is, how much, and how it is classified."""
        lines = []
        for component in self.mixture.components:
            record = self.substances.get(component.iupac_name.strip().casefold())
            name = component.display_name or component.iupac_name
            parts = [f"{name} (IUPAC: {component.iupac_name})"]
            if component.concentration_pct is not None:
                parts.append(f"{component.concentration_pct}% w/w")
            if record is not None and record.cas:
                parts.append(f"CAS {record.cas}")
            if record is not None and record.classifications:
                classified = ", ".join(
                    f"{item.hazard_class.value} Cat. {item.category} ({item.h_code})"
                    for item in record.classifications
                )
                parts.append(f"classified: {classified}")
            elif record is None or not record.resolved:
                parts.append("no hazard data resolved")
            lines.append(" | ".join(parts))
        return lines

    def data_gap_lines(self) -> list[str]:
        """What is missing, so the model writes "no data available" instead of guessing."""
        return [
            f"{gap.field}" + (f" ({gap.component})" if gap.component else "") + f": {gap.impact}"
            for gap in self.classification.data_gaps
        ] or ["None recorded."]

    def render(self) -> str:
        """The whole briefing as it appears in the prompt."""
        blocks = [
            (
                "CLASSIFICATION (fixed by the rule engine — do not change or restate as yours)",
                self.hazard_lines(),
            ),
            ("LABEL ELEMENTS", self.label_lines()),
            ("COMPONENTS", self.component_lines()),
            ("DATA GAPS", self.data_gap_lines()),
        ]
        rendered = []
        for heading, lines in blocks:
            body = "\n".join(f"- {line}" for line in lines)
            rendered.append(f"## {heading}\n{body}")
        return "\n\n".join(rendered)


def build_context(state: object) -> MixtureContext:
    """The briefing for one run, read off the graph state."""
    classification: MixtureClassification = state.classification  # type: ignore[attr-defined]
    return MixtureContext(
        classification=classification,
        mixture=state.input,  # type: ignore[attr-defined]
        substances=state.substances,  # type: ignore[attr-defined]
    )
