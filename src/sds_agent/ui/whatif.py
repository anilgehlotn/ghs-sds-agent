"""The concentration what-if: move one component, let another absorb the difference.

A mixture's concentrations have to sum to 100 %, and ``MixtureInput`` refuses more than that.
So a slider cannot move one component alone: something has to give, and the honest thing is to
say which. The user picks the absorber; the default is water if the mixture has any, because
that is the component a formulator would really top up with, and otherwise the largest other
component.

**Nothing here classifies.** It produces the component list to send to ``POST /classify``, and
the API answers. The comparison functions below reshape two API answers; they do not judge
either.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

WATER_NAMES = frozenset({"oxidane", "water"})
"""What to top up with by default, matched on the IUPAC name or the display name."""

TOTAL_PCT = 100.0
STEP_PCT = 0.5
"""How far one slider notch moves. Fine enough to find a threshold, coarse enough to drag."""

MIN_PCT = STEP_PCT
"""The least a component may be and still be in the mixture.

``Component.concentration_pct`` is ``gt=0``: a component at 0 % is not a mixture containing
none of it, it is a different mixture, and the API refuses the request rather than guess which
was meant. So the slider stops one notch above zero at both ends — the moving component never
reaches 0 %, and neither does whatever is absorbing the difference. Removing a component is a
separate act, done by deleting its row.
"""


@dataclass(frozen=True)
class Component:
    """One component, as the UI holds it and the API takes it."""

    iupac_name: str
    concentration_pct: float | None
    display_name: str | None = None

    @property
    def label(self) -> str:
        """What to call it on screen."""
        return self.display_name or self.iupac_name

    def payload(self) -> dict[str, Any]:
        """The component as ``POST /classify`` takes it."""
        body: dict[str, Any] = {"iupac_name": self.iupac_name}
        if self.concentration_pct is not None:
            body["concentration_pct"] = self.concentration_pct
        if self.display_name:
            body["display_name"] = self.display_name
        return body


def from_payload(components: Sequence[dict[str, Any]]) -> list[Component]:
    """The components of a ``/mixtures`` entry, or of an edited table."""
    return [
        Component(
            iupac_name=str(item.get("iupac_name", "")).strip(),
            concentration_pct=_as_float(item.get("concentration_pct")),
            display_name=(str(item["display_name"]) if item.get("display_name") else None),
        )
        for item in components
        if str(item.get("iupac_name", "")).strip()
    ]


def _as_float(value: Any) -> float | None:
    """A concentration, or None when the cell is empty."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def default_absorber(components: Sequence[Component], moving: int) -> int | None:
    """Which component should take up the difference, before the user says otherwise.

    Water if there is any — it is what a formulator tops up with, and it carries no
    classification of its own, so the rest of the mixture is what changes. Otherwise the
    largest other component, because it has the most room to give.
    """
    candidates = [
        index
        for index, component in enumerate(components)
        if index != moving and component.concentration_pct is not None
    ]
    if not candidates:
        return None
    water = [
        index
        for index in candidates
        if components[index].iupac_name.casefold() in WATER_NAMES
        or (components[index].display_name or "").casefold() in WATER_NAMES
    ]
    if water:
        return water[0]
    return max(candidates, key=lambda index: components[index].concentration_pct or 0.0)


def slider_bounds(
    components: Sequence[Component], moving: int, absorber: int | None
) -> tuple[float, float]:
    """How far the slider may go while still describing a mixture the API accepts.

    Bounded at both ends by :data:`MIN_PCT`, because a concentration of 0 is refused: the
    upper bound is the moving component's own concentration plus everything the absorber can
    give *while remaining in the mixture*. Stopping the slider there is better than letting it
    run on and having the request rejected, because a range that ends says why it ends.
    """
    current = components[moving].concentration_pct or 0.0
    if absorber is None:
        return min(MIN_PCT, current), current
    spare = max((components[absorber].concentration_pct or 0.0) - MIN_PCT, 0.0)
    return min(MIN_PCT, current), round(current + spare, 6)


def rebalance(
    components: Sequence[Component], moving: int, value: float, absorber: int | None
) -> list[Component]:
    """The component list with one concentration moved and one absorbing the difference.

    Rounded to six places because floating point otherwise leaves a mixture summing to
    100.00000000000001, which ``MixtureInput`` rejects — a tolerance exists, but a UI that
    relied on it would be relying on the wrong thing.
    """
    moved = list(components)
    before = moved[moving].concentration_pct or 0.0
    delta = round(value - before, 6)
    moved[moving] = Component(
        iupac_name=moved[moving].iupac_name,
        concentration_pct=round(value, 6),
        display_name=moved[moving].display_name,
    )
    if absorber is None or delta == 0.0:
        return moved
    taken = (moved[absorber].concentration_pct or 0.0) - delta
    moved[absorber] = Component(
        iupac_name=moved[absorber].iupac_name,
        concentration_pct=round(max(taken, MIN_PCT), 6),
        display_name=moved[absorber].display_name,
    )
    return moved


def total(components: Sequence[Component]) -> float:
    """What the concentrations add up to, for the UI to show beside the slider."""
    return round(sum(component.concentration_pct or 0.0 for component in components), 6)


def payload(components: Sequence[Component]) -> dict[str, Any]:
    """The whole mixture as ``POST /classify`` takes it."""
    return {"components": [component.payload() for component in components]}


# ------------------------------------------------------------------------------------------
# Comparing two answers from the API
# ------------------------------------------------------------------------------------------

APPEARED = "appeared"
DISAPPEARED = "disappeared"
UNCHANGED = "unchanged"


@dataclass(frozen=True)
class CodeChange:
    """One H-code, and what moving the slider did to it."""

    h_code: str
    state: str
    margin: str = ""

    @property
    def icon(self) -> str:
        """A glyph, so the change is visible without reading the column."""
        return {APPEARED: "🆕", DISAPPEARED: "❌", UNCHANGED: "•"}[self.state]


def compare_codes(
    original: Sequence[str], current: Sequence[str], margins: dict[str, str] | None = None
) -> list[CodeChange]:
    """Every H-code in either answer, and whether it appeared, went or stayed.

    Both lists come from ``/classify``; the comparison is a set difference over what the API
    said, which is the only thing a UI is entitled to do with a classification.
    """
    margins = margins or {}
    before, after = set(original), set(current)
    changes = []
    for code in sorted(before | after):
        if code in after and code not in before:
            state = APPEARED
        elif code in before and code not in after:
            state = DISAPPEARED
        else:
            state = UNCHANGED
        changes.append(CodeChange(h_code=code, state=state, margin=margins.get(code, "")))
    return changes


@dataclass(frozen=True)
class SwitchPoint:
    """Where one hazard turns on or off as the slider moves."""

    h_code: str
    state: str
    """``appeared`` or ``disappeared``, as the concentration rises."""

    at_pct: float
    """The first concentration at which the API reported the change."""

    previous_pct: float
    """The step before it, so the reader knows how wide the bracket is."""


def sweep(
    classify: Any,
    components: Sequence[Component],
    moving: int,
    absorber: int | None,
    *,
    low: float,
    high: float,
    step: float,
) -> tuple[list[tuple[float, list[str]]], list[SwitchPoint]]:
    """Classify the whole slider range, and say where each hazard switched.

    ``classify`` is the API call, passed in rather than reached for: the sweep is one
    ``/classify`` per step and the UI caches them, so dragging back over ground already swept
    costs nothing. Every classification in the result came from the engine; this function only
    notices where two consecutive answers differ.
    """
    points: list[tuple[float, list[str]]] = []
    value = low
    while value <= high + 1e-9:
        answer = classify(payload(rebalance(components, moving, round(value, 6), absorber)))
        points.append((round(value, 6), codes_of(answer)))
        value = round(value + step, 6)

    switches: list[SwitchPoint] = []
    for (before_pct, before), (at_pct, after) in zip(points, points[1:], strict=False):
        for code in sorted(set(after) - set(before)):
            switches.append(
                SwitchPoint(h_code=code, state=APPEARED, at_pct=at_pct, previous_pct=before_pct)
            )
        for code in sorted(set(before) - set(after)):
            switches.append(
                SwitchPoint(h_code=code, state=DISAPPEARED, at_pct=at_pct, previous_pct=before_pct)
            )
    return points, switches


def codes_of(response: dict[str, Any]) -> list[str]:
    """The H-codes in a ``/classify`` response, in a stable order."""
    hazards = (response.get("classification") or {}).get("hazards") or []
    return sorted({str(hazard.get("h_code")) for hazard in hazards if hazard.get("h_code")})


def margins_of(response: dict[str, Any]) -> dict[str, str]:
    """Each H-code's margin, worded as the sheet words it."""
    from sds_agent.render.markdown import margin_text

    return {
        str(row.get("h_code")): margin_text(row.get("margin_pct"), str(row.get("margin_unit", "")))
        for row in response.get("derivations") or []
    }
