"""Everything the UI does that is not drawing: parsing, rebalancing, building rows.

Kept apart from the Streamlit app on purpose. A Streamlit script is hard to test and easy to
hide logic in, and the logic here is exactly the kind that would be wrong quietly — an SSE
frame split across two chunks, a what-if slider that lets the concentrations stop summing to
100 %, a margin printed without its unit. None of it imports Streamlit, so all of it is tested
directly.

**The UI classifies nothing.** Every number here arrives from the API; these functions
reshape what it sent and never compute a hazard, a margin or a status.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sds_agent.render.markdown import margin_text, passed_banner

EVENT_PREFIX = "event: "
DATA_PREFIX = "data: "
COMMENT_PREFIX = ":"
"""An SSE comment, which the keep-alive uses. Discarded, as the protocol says."""

DOCUMENT_EVENT = "run_document"
"""The message the API sends after ``run_finished``, carrying the finished document."""

TERMINAL_EVENTS = frozenset({"run_finished", "error"})
"""Events after which no further progress is expected."""


class SseDecoder:
    """Turns a stream of text chunks into complete Server-Sent Events.

    A chunk boundary has nothing to do with a message boundary: one read can carry half a
    frame, or three frames and a bit. Everything up to the last blank line is dispatched and
    the remainder is held for the next chunk, which is what keeps a 30 KB document event —
    arriving in several reads — from being parsed as several broken ones.
    """

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> list[tuple[str, dict[str, Any]]]:
        """Add a chunk and return every complete event it finished."""
        self._buffer += chunk
        events: list[tuple[str, dict[str, Any]]] = []
        while "\n\n" in self._buffer:
            frame, _, rest = self._buffer.partition("\n\n")
            self._buffer = rest
            parsed = parse_frame(frame)
            if parsed is not None:
                events.append(parsed)
        return events


def parse_frame(frame: str) -> tuple[str, dict[str, Any]] | None:
    """One SSE frame as (event name, payload), or None for a comment or a blank.

    ``data:`` is accumulated across lines, as the protocol allows, though the API writes it on
    one. A frame whose data is not JSON is dropped rather than raised on: a UI that crashed on
    one malformed frame would lose the run it was watching.
    """
    name = ""
    data_lines: list[str] = []
    for line in frame.splitlines():
        if not line.strip() or line.startswith(COMMENT_PREFIX):
            continue
        if line.startswith(EVENT_PREFIX):
            name = line[len(EVENT_PREFIX) :].strip()
        elif line.startswith(DATA_PREFIX):
            data_lines.append(line[len(DATA_PREFIX) :])
    if not name and not data_lines:
        return None
    try:
        payload = json.loads("\n".join(data_lines)) if data_lines else {}
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return name or str(payload.get("type", "")), payload


# ------------------------------------------------------------------------------------------
# Progress
# ------------------------------------------------------------------------------------------

STATE_ORDER = {"running": 0, "retrying": 1, "failed": 2, "done": 3}
"""How a node's state reads. Only used for display; the API decides what happened."""


@dataclass
class NodeProgress:
    """One node of the graph, as far as the stream has said."""

    node: str
    state: str = "running"
    message: str = ""
    attempts: int = 0
    sections: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def icon(self) -> str:
        """A glyph for the state, so a long list can be scanned rather than read."""
        return {"running": "⏳", "retrying": "🔁", "failed": "⚠️", "done": "✅"}.get(self.state, "•")

    def row(self) -> dict[str, Any]:
        """One table row."""
        return {
            "": self.icon,
            "step": self.node,
            "state": self.state,
            "attempts": self.attempts or 1,
            "sections": ", ".join(str(number) for number in sorted(self.sections)) or "—",
            "latest": self.message,
        }


@dataclass
class RunProgress:
    """What the stream has said so far about one run.

    Fed one event at a time, so the display can be redrawn after each without the UI holding
    any opinion about what the run is doing.
    """

    nodes: dict[str, NodeProgress] = field(default_factory=dict)
    sections_ready: set[int] = field(default_factory=set)
    finished: dict[str, Any] | None = None
    document: dict[str, Any] | None = None
    error: str = ""

    def apply(self, name: str, payload: dict[str, Any]) -> None:
        """Record one event."""
        if name == DOCUMENT_EVENT:
            self.document = payload
            return
        kind = payload.get("type") or name
        node = payload.get("node")
        message = str(payload.get("message", ""))
        if kind == "run_finished":
            self.finished = dict(payload.get("data") or {})
            for progress in self.nodes.values():
                if progress.state == "running":
                    progress.state = "done"
            return
        if kind == "error":
            self.error = message
            return
        if not node:
            return
        progress = self.nodes.setdefault(node, NodeProgress(node=node))
        if kind == "node_started":
            progress.state = "running"
            progress.message = message
            progress.attempts = int((payload.get("data") or {}).get("attempt", 0)) + 1
        elif kind == "node_finished":
            progress.state = "done" if progress.state != "failed" else progress.state
            progress.message = message
        elif kind == "retry":
            progress.state = "retrying"
            progress.attempts = int((payload.get("data") or {}).get("attempt", progress.attempts))
            progress.message = message
        elif kind == "validation_failed":
            progress.state = "failed"
            progress.problems.append(message)
            progress.message = message
        elif kind == "section_ready":
            number = payload.get("section")
            if isinstance(number, int):
                progress.sections.append(number)
                self.sections_ready.add(number)

    def rows(self) -> list[dict[str, Any]]:
        """The progress table, in the order the nodes first appeared."""
        return [progress.row() for progress in self.nodes.values()]

    @property
    def done(self) -> bool:
        """Whether the run has reported its verdict."""
        return self.finished is not None or bool(self.error)


# ------------------------------------------------------------------------------------------
# The status banner
# ------------------------------------------------------------------------------------------


@dataclass
class Banner:
    """What to show above the finished sheet. Every word of it comes from the API."""

    level: str
    """``success``, ``warning`` or ``error`` — which Streamlit box to use."""

    headline: str
    reasons: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    """The component warnings, already worded, if any."""


def document_payload(event: dict[str, Any] | None) -> dict[str, Any]:
    """The JSON document inside a ``run_document`` event.

    The event carries the run id, the name, the status, the Markdown **and** the document, so
    the verification report is one level down. Reading the event as though it were the
    document is a silent failure — ``verification`` comes back empty, and the banner simply
    stops saying how much of the sheet is undetermined and why it needs review. That happened;
    hence one named accessor used everywhere rather than a subscript repeated at each use.
    """
    found = (event or {}).get("document")
    return dict(found) if isinstance(found, dict) else {}


def verification_of(event: dict[str, Any] | None) -> dict[str, Any]:
    """The L0 to L5 report inside a ``run_document`` event."""
    found = document_payload(event).get("verification")
    return dict(found) if isinstance(found, dict) else {}


NEEDS_REVIEW_HEADLINE = (
    "NEEDS REVIEW — this document must be read by a competent person before it is issued"
)
"""What the banner says when L5 did not approve. The reasons follow, from the API."""


def banner_for(finished: dict[str, Any] | None, document: dict[str, Any] | None) -> Banner:
    """The status banner for a finished run.

    ``document`` is the whole ``run_document`` event, not the document inside it; the
    verification report is found through :func:`verification_of`.

    ``run_finished`` carries the verdict and the three component lists; the document's
    verification report carries the L5 reasons and ``not_determined_count``, which is the
    count the Markdown banner prints. Nothing is recomputed and nothing is parsed out of the
    rendered sheet: the wording of the passing sentence comes from the renderer's own
    ``passed_banner``, so the screen and the sheet cannot drift apart, and the number in it
    comes from the API.

    "Verification passed" is not the same claim as "the sheet is complete", which is why the
    count is in the headline rather than somewhere a reader might not look.
    """
    if finished is None:
        return Banner(level="warning", headline="The run did not report a verdict.")

    status = str(finished.get("status", "unknown"))
    verification = verification_of(document)
    reasons = [str(reason) for reason in verification.get("reasons") or []]
    components = component_warnings(finished)

    if status == "approved":
        count = verification.get("not_determined_count")
        headline = passed_banner(int(count)) if isinstance(count, int) else "VERIFICATION PASSED"
        return Banner(level="success", headline=headline.replace("**", ""), components=components)

    return Banner(
        level="error" if status != "unknown" else "warning",
        headline=NEEDS_REVIEW_HEADLINE,
        reasons=reasons,
        components=components,
    )


COMPONENT_WARNINGS: dict[str, str] = {
    "unidentified_components": (
        "not identified, so they contributed nothing to any rule — treat the hazards as incomplete"
    ),
    "components_without_concentration": (
        "supplied with no concentration, so every mixture rule excluded them"
    ),
    "components_without_hazard_data": ("identified but carrying no classification from any source"),
}
"""The three ways a component can have counted for nothing, as the sheet words them."""


def component_warnings(finished: dict[str, Any]) -> list[str]:
    """One line per component warning the run reported."""
    lines = []
    for key, tail in COMPONENT_WARNINGS.items():
        names = [str(name) for name in finished.get(key) or []]
        if names:
            lines.append(f"**{', '.join(names)}** — {tail}.")
    return lines


# ------------------------------------------------------------------------------------------
# The "Why?" rows
# ------------------------------------------------------------------------------------------


@dataclass
class HazardView:
    """One hazard as the Why? view shows it. Nothing here is computed."""

    h_code: str
    hazard_class: str
    category: str
    confidence: str
    rule_id: str
    computation: str
    citation: str
    margin: str
    inputs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def title(self) -> str:
        """The expander label."""
        return f"{self.h_code} — {self.hazard_class.replace('_', ' ')}, Category {self.category}"


def hazard_views(derivations: Sequence[dict[str, Any]]) -> list[HazardView]:
    """The derivations the API returned, as the Why? view needs them.

    The margin is formatted with the renderer's own ``margin_text``, so "+130 % of threshold"
    and "not applicable to this rule" read the same on screen as in the Markdown sheet. A
    margin printed without its unit would be meaningless — that was #41 — and the UI gets no
    say in the wording.
    """
    views = []
    for row in derivations:
        views.append(
            HazardView(
                h_code=str(row.get("h_code", "")),
                hazard_class=str(row.get("hazard_class", "")),
                category=str(row.get("category", "")),
                confidence=str(row.get("confidence", "")),
                rule_id=str(row.get("rule_id", "")),
                computation=str(row.get("computation", "")),
                citation=str(row.get("citation", "")),
                margin=margin_text(row.get("margin_pct"), str(row.get("margin_unit", ""))),
                inputs=[dict(item) for item in row.get("inputs") or []],
            )
        )
    return views


def input_rows(view: HazardView) -> list[dict[str, Any]]:
    """One hazard's component inputs, as a table."""
    return [
        {
            "component": item.get("component"),
            "category": item.get("category") or "—",
            "concentration (% w/w)": item.get("concentration_pct"),
            "value": item.get("value"),
            "note": item.get("note") or "",
        }
        for item in view.inputs
    ]


def gap_rows(data_gaps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The data gaps, as a table."""
    return [
        {
            "field": gap.get("field"),
            "component": gap.get("component") or "—",
            "raised by": gap.get("raised_by") or "—",
            "impact": gap.get("impact"),
            "recommendation": gap.get("recommendation"),
        }
        for gap in data_gaps
    ]


def check_rows(verification: dict[str, Any]) -> list[dict[str, Any]]:
    """The L5 checks, as a table."""
    return [
        {
            "": "✅" if check.get("passed") else "❌",
            "check": check.get("id"),
            "detail": check.get("detail"),
        }
        for check in verification.get("checks") or []
    ]


def issue_rows(verification: dict[str, Any]) -> list[dict[str, Any]]:
    """Every L0 to L5 finding, flattened, in layer order."""
    rows = []
    for layer, issues in (verification.get("issues_by_layer") or {}).items():
        for found in issues:
            rows.append(
                {
                    "layer": layer,
                    "severity": found.get("severity"),
                    "rule": found.get("rule_id"),
                    "section": found.get("section") if found.get("section") is not None else "—",
                    "field": found.get("field") or "—",
                    "message": found.get("message"),
                }
            )
    return rows
