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

VERIFICATION_NODES = frozenset({"verify", "auditor", "supervisor_final"})
"""The nodes whose job is to find things, so that finding something is not a malfunction.

These three report: L0–L3 in ``verify``, the auditor at L4, the thirteen checks at L5. Each
announces what it found through ``validation_failed``, and a display that reads that event as
"this step failed" says the auditor broke when the auditor worked — which is what happened,
and what sent a reader looking for a crash that was a finding. A step that completes with
findings is ``blocked``; one that completes without any ``passed``; and ``failed`` is kept for
a step that did not complete at all.
"""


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
        return {
            "running": "⏳",
            "retrying": "🔁",
            "blocked": "🚫",
            "failed": "⚠️",
            "passed": "✅",
            "done": "✅",
        }.get(self.state, "•")

    @property
    def label(self) -> str:
        """The state as the row says it, with the count when there is one to give.

        "blocked" alone would send a reader to the findings table to learn how much there is
        to read; the number is the first thing they want and it is already here.
        """
        if self.state == "blocked":
            return f"blocked — {len(self.problems)} finding(s)"
        return self.state

    def row(self) -> dict[str, Any]:
        """One table row."""
        return {
            "": self.icon,
            "step": self.node,
            "state": self.label,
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
            # Whatever was still in flight is settled by the run ending, one way or the
            # other. A row left reading "running" after the run is over is the display
            # telling the reader something it knows to be untrue.
            settled = "failed" if self.failed else "done"
            for progress in self.nodes.values():
                if progress.state == "running":
                    progress.state = settled
            return
        if kind == "error":
            self.error = message
            for progress in self.nodes.values():
                if progress.state == "running":
                    progress.state = "failed"
            return
        if not node:
            return
        progress = self.nodes.setdefault(node, NodeProgress(node=node))
        if kind == "node_started":
            progress.state = "running"
            progress.message = message
            progress.attempts = int((payload.get("data") or {}).get("attempt", 0)) + 1
        elif kind == "node_finished":
            progress.state = self._completed(progress)
            progress.message = message
        elif kind == "retry":
            progress.state = "retrying"
            progress.attempts = int((payload.get("data") or {}).get("attempt", progress.attempts))
            progress.message = message
        elif kind == "validation_failed":
            # Recorded, and the state left alone: this event means the step found
            # something, which it cannot have done without running, and whether that
            # amounts to "blocked" is known only when the step completes.
            progress.problems.append(message)
            progress.message = message
        elif kind == "section_ready":
            number = payload.get("section")
            if isinstance(number, int):
                progress.sections.append(number)
                self.sections_ready.add(number)

    @staticmethod
    def _completed(progress: NodeProgress) -> str:
        """What a step's row says once the step has finished.

        A verification step is the only kind that can be *blocked*: it exists to look for
        problems, so finding some is the step working and is worth a word of its own. Every
        other node either wrote what it was asked for or raised, and "done" is all there is
        to say about it.
        """
        if progress.node not in VERIFICATION_NODES:
            return "done"
        return "blocked" if progress.problems else "passed"

    def rows(self) -> list[dict[str, Any]]:
        """The progress table, in the order the nodes first appeared."""
        return [progress.row() for progress in self.nodes.values()]

    @property
    def status(self) -> str:
        """The verdict the stream reported, or ``failed`` when it never reported one.

        Never ``unknown``. A run that said nothing about how it ended did not end well, and
        a reader offered a third word has no way to act on it — which is what "Run finished
        — unknown" did on the live demo. Read after a run, where the only question is which
        of the three outcomes this was.
        """
        return str((self.finished or {}).get("status", "")) or "failed"

    @property
    def failed(self) -> bool:
        """Whether this run produced no sheet at all. ``needs_review`` is not this."""
        return self.status == "failed"

    @property
    def reason(self) -> str:
        """The short reason a failed run gives for itself. Never a traceback."""
        return str((self.finished or {}).get("reason", ""))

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
    margin_label: str = ""
    """The margin as a full sentence — H-code, figure, unit and threshold.

    ``margin`` is the figure alone, as Appendix A prints it in a context that has already
    named the hazard; this is what the screen shows, where a figure has to carry its own
    label.
    """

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
                margin_label=margin_label(row),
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


# ------------------------------------------------------------------------------------------
# The dashboard tiles
# ------------------------------------------------------------------------------------------

STATUS_TONES = {"approved": "ok", "needs_review": "danger"}
"""The two verdicts L5 reports. Anything else is drawn as unknown, not guessed at."""

SIGNAL_WORD_TONES = {"danger": "danger", "warning": "warning"}
"""The label's own signal word, lower-cased, mapped to its fixed colour."""

NODE_TONES = {
    "done": "ok",
    "passed": "ok",
    "running": "neutral",
    "retrying": "warning",
    "blocked": "danger",
    "failed": "danger",
}
"""One colour per node state, for the progress dots."""


def classification_of(document: dict[str, Any] | None) -> dict[str, Any]:
    """Section 2's classification block inside a ``run_document`` event.

    This is where the hazards and the label live in a finished document, and it is the only
    place the UI reads them from: the top-row tiles and the rendered sheet then cannot
    disagree, because both come from the same block the rule engine wrote.
    """
    sections = document_payload(document).get("document")
    if not isinstance(sections, dict):
        return {}
    section_2 = sections.get("section_2")
    found = section_2.get("classification") if isinstance(section_2, dict) else None
    return dict(found) if isinstance(found, dict) else {}


def signal_word_of(document: dict[str, Any] | None) -> str | None:
    """The label's signal word, or ``None`` when the label carries none.

    A mixture can be classified and still have no signal word, and that is not the same thing
    as a missing one; either way the UI has nothing to print, so the tile is hatched.
    """
    label = classification_of(document).get("label") or {}
    word = str(label.get("signal_word") or "").strip()
    return word or None


def h_codes_of(document: dict[str, Any] | None) -> list[str]:
    """The H-codes of a finished document, from Section 2's hazard list."""
    hazards = classification_of(document).get("hazards") or []
    return [str(hazard.get("h_code")) for hazard in hazards if hazard.get("h_code")]


def not_determined_count(document: dict[str, Any] | None) -> int | None:
    """How many fields the run could not determine, as the verification report counted it."""
    count = verification_of(document).get("not_determined_count")
    return int(count) if isinstance(count, int) else None


def data_gap_count(document: dict[str, Any] | None) -> int:
    """How many data gaps the run recorded."""
    return len(document_payload(document).get("data_gaps") or [])


# ------------------------------------------------------------------------------------------
# Margins, each kept inside its own unit
# ------------------------------------------------------------------------------------------

NOT_APPLICABLE = "not_applicable"
"""The unit a rule records when it reached its result without a numeric threshold."""

COMPARABLE_UNITS = ("percent_of_threshold", "percentage_points", "percent_of_estimate")
"""The units that carry a number, in the order the UI prefers when it must choose one.

**Margins in different units are different quantities and are never compared or drawn to a
common scale.** ``+0.4 percentage points`` is a concentration difference, ``+130 % of
threshold`` is a ratio and ``+260 % of estimate`` runs in the opposite direction — the
hazard is worse as the number falls. Ranking them against each other, or drawing them to one
bar length, would state a relation the engine never computed. Everything below therefore
works one unit at a time: :func:`margin_groups` splits the derivations by unit before it
scales anything, and :func:`tightest_margin` requires the caller to name the unit it means.
"""

MARGIN_PHRASING: dict[str, str] = {
    "percent_of_threshold": (
        "the weighted sum sits {margin:g} % above the threshold this rule compares it against"
    ),
    "percentage_points": "{margin:g} percentage points above the {limit} cut-off",
    "percent_of_estimate": ("the category cutoff lies {margin:g} % above the computed ATE_mix"),
}
"""How each margin reads in full, in words. ``{limit}`` is filled from the rule's own inputs.

A bare number is not a statement about anything: ``+0.4`` next to a bar says neither what it
measures nor what it is measured against. Each of these names the quantity, and the H-code is
prefixed by :func:`margin_label`, so no figure on the page stands on its own.
"""

NOT_APPLICABLE_PHRASING = (
    "this rule reaches its result without a numeric threshold, so it reports no margin"
)

DIAL_SUFFIX: dict[str, str] = {
    "percent_of_threshold": "%",
    "percentage_points": "pp",
    "percent_of_estimate": "%",
}
"""The shortest honest suffix for the figure inside a dial, where a sentence will not fit.

Short, but never absent: the caption under the dial carries the full wording, and the figure
itself still says which quantity it is so it cannot be read as the other one.
"""

UNIT_WORDS: dict[str, str] = {
    "percent_of_threshold": "% of threshold",
    "percentage_points": "percentage points",
    "percent_of_estimate": "% above the computed ATE_mix",
}
"""The short name of each unit, for a group heading. The same wording the sheet uses."""


def margin_unit_of(derivation: dict[str, Any]) -> str:
    """One derivation's margin unit, defaulting to ``not_applicable``.

    A row carrying no numeric margin is ``not_applicable`` whatever it says, because there is
    nothing to place on a scale.
    """
    unit = str(derivation.get("margin_unit") or NOT_APPLICABLE)
    if not isinstance(derivation.get("margin_pct"), int | float):
        return NOT_APPLICABLE
    return unit if unit in COMPARABLE_UNITS else NOT_APPLICABLE


def threshold_limit(derivation: dict[str, Any]) -> str | None:
    """The cut-off a ``percentage_points`` margin is measured from, worded, or ``None``.

    Only this unit has a threshold the response states unambiguously: a single-component rule
    compares one concentration with one limit, and that limit is the ``value`` on its inputs.
    A summation rule's margin is measured against the sum's own threshold rather than against
    any one component's limit, and the ATE rule's cutoff is one of several numbers on the
    inputs — so for those this returns ``None`` and the wording names the threshold in words
    instead of printing a figure the data does not single out.
    """
    if margin_unit_of(derivation) != "percentage_points":
        return None
    limits = {
        float(item["value"])
        for item in derivation.get("inputs") or []
        if isinstance(item.get("value"), int | float)
    }
    if len(limits) != 1:
        return None
    return f"{limits.pop():g} % w/w"


def dial_figure(derivation: dict[str, Any]) -> str:
    """The margin as it fits inside a dial: a signed figure and its unit's short suffix."""
    unit = margin_unit_of(derivation)
    if unit == NOT_APPLICABLE:
        return "—"
    return f"{float(derivation['margin_pct']):+.0f} {DIAL_SUFFIX[unit]}"


def margin_label(derivation: dict[str, Any]) -> str:
    """One margin as a full sentence: the H-code, the figure, its unit and its threshold.

    This is the only wording the UI prints beside a bar or a gauge. Nothing here is computed —
    the figure is the API's ``margin_pct`` and the limit is the API's input ``value``.
    """
    h_code = str(derivation.get("h_code", "")) or "this hazard"
    unit = margin_unit_of(derivation)
    if unit == NOT_APPLICABLE:
        return f"{h_code} — {NOT_APPLICABLE_PHRASING}"
    margin = float(derivation["margin_pct"])
    limit = threshold_limit(derivation)
    phrase = MARGIN_PHRASING[unit].format(margin=margin, limit=limit or "rule's own")
    return f"{h_code} — {phrase}"


@dataclass(frozen=True)
class MarginBar:
    """One hazard's margin, drawn only against others measured the same way.

    ``fraction`` is the bar's length within its own unit group and is never a figure the
    reader is shown; ``label`` is. A bar with ``fraction`` ``None`` carries no number at all
    and is hatched.
    """

    h_code: str
    unit: str
    margin_pct: float | None
    fraction: float | None
    label: str
    text: str
    """The margin as ``margin_text`` words it, for the places that show a column of them."""

    tone: str = "danger"


@dataclass(frozen=True)
class MarginGroup:
    """Every margin measured in one unit, scaled against the largest of them.

    ``full`` says what a full bar means, so the scale is stated rather than assumed, and it is
    the group's own largest margin: there is no natural maximum shared by these units, and
    inventing one would be the same mistake as comparing across them.
    """

    unit: str
    unit_words: str
    full: float
    full_label: str
    bars: list[MarginBar]


def _bar(derivation: dict[str, Any], unit: str, full: float) -> MarginBar:
    """One bar, scaled only against ``full``, which is its own unit group's largest."""
    margin = derivation.get("margin_pct")
    numeric = isinstance(margin, int | float)
    value = float(margin) if numeric else None
    return MarginBar(
        h_code=str(derivation.get("h_code", "")),
        unit=unit,
        margin_pct=value,
        fraction=(abs(value) / full if full > 0 else 0.0) if value is not None else None,
        label=margin_label(derivation),
        text=margin_text(value, str(derivation.get("margin_unit", ""))),
    )


def margin_groups(
    derivations: Sequence[dict[str, Any]],
) -> tuple[list[MarginGroup], list[MarginBar]]:
    """The derivations as one group of bars per unit, plus the ones with no margin at all.

    Each group is scaled against its own largest margin and nothing else, so no bar's length
    can be read against a bar in another group. The groups come back in
    :data:`COMPARABLE_UNITS` order; the second element is every ``not_applicable`` row, which
    belongs to no scale and is drawn hatched.
    """
    groups = []
    for unit in COMPARABLE_UNITS:
        rows = [row for row in derivations if margin_unit_of(row) == unit]
        if not rows:
            continue
        full = max(abs(float(row["margin_pct"])) for row in rows)
        groups.append(
            MarginGroup(
                unit=unit,
                unit_words=UNIT_WORDS[unit],
                full=full,
                full_label=margin_text(full, unit),
                bars=[_bar(row, unit, full) for row in rows],
            )
        )
    missing = [
        _bar(row, NOT_APPLICABLE, 0.0)
        for row in derivations
        if margin_unit_of(row) == NOT_APPLICABLE
    ]
    return groups, missing


def dominant_unit(derivations: Sequence[dict[str, Any]]) -> str | None:
    """Which unit the most derivations are measured in, or ``None`` if none carries a margin.

    Used where one figure has room to be shown and the unit has to be chosen rather than
    offered. Ties go to the earlier entry in :data:`COMPARABLE_UNITS`, so the choice is the
    same every time the same answer comes back.
    """
    counts = [
        (sum(1 for row in derivations if margin_unit_of(row) == unit), -index, unit)
        for index, unit in enumerate(COMPARABLE_UNITS)
    ]
    best = max(counts)
    return best[2] if best[0] else None


def tightest_margin(derivations: Sequence[dict[str, Any]], *, unit: str) -> dict[str, Any] | None:
    """The derivation closest to its threshold **among those measured in ``unit``**.

    ``unit`` is required and the rows are filtered by it before anything is compared, which is
    what keeps a 0.4 percentage-point margin from being called tighter than a +130 % of
    threshold one: those two numbers do not describe the same quantity, and the smaller is not
    the nearer. ``not_applicable`` rows are skipped, having nothing to be close to.

    A selection, not a computation: the row returned is one the API sent, unchanged.
    """
    if unit not in COMPARABLE_UNITS:
        return None
    rows = [row for row in derivations if margin_unit_of(row) == unit]
    if not rows:
        return None
    return min(rows, key=lambda row: abs(float(row["margin_pct"])))


# ------------------------------------------------------------------------------------------
# The public demo notice
# ------------------------------------------------------------------------------------------

PUBLIC_DEMO_NOTICE = (
    "Public demo \u2014 classification, H-codes and every number come from the deterministic "
    "rule engine; section prose is written by an LLM on a free tier, with a fallback chain "
    "that ends in templated prose (the chain configured here is listed below). The Purple "
    "Book index is not loaded here, so prose is not grounded in it and Purple Book provision "
    "citations are not verified \u2014 L3 reports that as a warning, not a failure. "
    "Full system: see the GitHub README."
)
"""What the hosted demo says about itself, above everything else on the page.

Shown only when the server reports ``public_demo``. A demo that looked like the full system
would be a claim this project does not make: the rule engine is the same one, the prose is
written on a free tier with no Purple Book behind it, and a reader comparing this sheet with
the committed examples deserves to know which of those differences is which.

Two things it is careful **not** to say.

It does not claim the missing index makes runs end in ``needs_review``. Without a retriever
L3 does not check provision citations at all: it records one ``L3.index.unavailable``
finding at severity ``warning``, and a warning moves no verdict. A measured live demo run
came back ``approved`` with no finding at any layer, so "the index is missing, therefore the
sheet needs review" would be a false explanation offered for a real outcome \u2014 the worst
kind of sentence to put on a page whose subject is traceability.

It does not name the providers in the chain either. Which are configured is a property of
the deployment, not of this sentence, and a notice naming Groq on a Space whose chain is
``gemini,template`` would be wrong in the one place a reader looks to find out. The table
under it reads the chain from ``/health``, so it is right by construction.
"""

TEMPLATE_ONLY_NOTICE = (
    "No LLM key is configured on this server, so every section's prose comes from the "
    "statements the rule engine selected, not from a model. The classification is unaffected."
)
"""Shown when the chain has no credentialled link at all. Says so rather than looking normal."""

DEMO_FAILURE_NOTICE = (
    "Could not generate this sheet right now — please try again shortly, or see the GitHub README."
)
"""The only thing a visitor to the public demo is told when a run produced nothing.

Calm, actionable, and complete: there is nothing a visitor can do with a stack trace, an
exception class name or a provider's refusal, and showing one would be an invitation to read
the deployment's internals rather than the project. The technical reason exists — it is in
the server log in full, and in ``/runs/{id}`` as a sentence of exception types — so nothing
is lost by keeping it out of here.

Outside demo mode this is not used at all: see :func:`failure_notice`.
"""


def failure_notice(progress: "RunProgress", *, public_demo: bool) -> str:
    """The one line to show when a run came back with no sheet, and ``""`` otherwise.

    The two audiences want opposite things from this, which is why the flag is a parameter
    rather than a setting read here. A visitor to the hosted demo wants to know whether to
    try again. Whoever is running this locally is almost certainly the person who caused the
    failure and needs the real words, so they get the reason the run gave and the error the
    stream reported — a bug that hides behind a soothing sentence on a developer's own
    machine is a bug that ships.
    """
    if not progress.failed:
        return ""
    if public_demo:
        return DEMO_FAILURE_NOTICE
    return progress.reason or progress.error or "The run produced no sheet, and gave no reason."


def provider_rows(health: dict[str, Any]) -> list[dict[str, Any]]:
    """The provider chain from ``/health``, as a table: names and configured yes/no.

    Nothing here is a key or part of one — the server sends a variable *name* and a boolean,
    and this only reshapes them.
    """
    return [
        {
            "provider": str(row.get("provider", "")),
            "key": f"key {row.get('slot')}" if row.get("slot") else "no key needed",
            "variable": str(row.get("key_var") or "\u2014"),
            "configured": "yes" if row.get("configured") else "no",
        }
        for row in health.get("providers") or []
    ]


def has_live_provider(health: dict[str, Any]) -> bool:
    """Whether any credentialled link of the chain has its key set.

    ``template`` needs no key and is always configured, so it is excluded: counting it would
    turn "nothing is configured" into "something is", which is the exact confusion the
    template-only notice exists to prevent.
    """
    return any(
        row.get("configured") and row.get("key_var") for row in health.get("providers") or []
    )
