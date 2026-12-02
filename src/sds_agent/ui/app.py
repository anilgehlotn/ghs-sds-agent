"""The Streamlit UI: run a mixture, watch it, read the sheet, ask why, move a slider.

**The UI displays and nothing else.** It classifies nothing, computes no margin and decides no
status: every figure on every screen arrived from `/health`, `/mixtures`, `/classify`,
`/sds/stream` or `/runs/{id}`. Where a number would have to be derived, it is read from the
API's own answer instead — the margins are formatted by the renderer's own `margin_text`, the
status banner repeats L5's verdict and reasons, and the what-if panel sends concentrations and
shows what came back.

Run it with ``uv run sds-agent ui``, which needs ``uv run sds-agent serve`` in another
terminal.
"""

from typing import Any

import httpx
import streamlit as st

from sds_agent.ui import whatif
from sds_agent.ui.client import ApiClient, unreachable_message
from sds_agent.ui.data import (
    RunProgress,
    banner_for,
    check_rows,
    document_payload,
    gap_rows,
    hazard_views,
    input_rows,
    issue_rows,
)

PAGE_TITLE = "GHS SDS agent"
MIXTURE_SOURCE_EVAL = "An evaluation mixture"
MIXTURE_SOURCE_CUSTOM = "Enter components"


def main() -> None:
    """Draw the whole page."""
    st.set_page_config(page_title=PAGE_TITLE, page_icon="🧪", layout="wide")
    client = ApiClient()
    st.title("🧪 GHS Safety Data Sheet agent")
    st.caption(
        "The classification is deterministic and comes from the rule engine. This page only "
        "displays what the API returns — it classifies nothing itself."
    )

    health = _sidebar(client)
    components = _mixture_picker(client)
    _run_section(client, components, health)
    if st.session_state.get("document"):
        _results(st.session_state["document"])
    _whatif(client, components)


# ------------------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------------------


def _sidebar(client: ApiClient) -> dict[str, Any]:
    """Server status, straight from /health."""
    with st.sidebar:
        st.header("Server")
        st.caption(client.base_url)
        try:
            health = client.health()
        except (httpx.HTTPError, OSError) as error:
            st.error(unreachable_message(error, client.base_url))
            return {}

        st.metric("Mode", health.get("mode", "?"))
        st.write(f"**Grounding:** {health.get('grounding', '?')}")
        if health.get("busy"):
            st.warning("A run is in progress. One run is served at a time.")
        else:
            st.success("Ready")
        st.caption(
            f"version {health.get('version', '?')} · commit "
            f"{str(health.get('git_commit', ''))[:8]}"
            + (" (uncommitted changes)" if health.get("git_dirty") else "")
        )
        if st.button("Refresh status"):
            st.rerun()
        return health


# ------------------------------------------------------------------------------------------
# Choosing a mixture
# ------------------------------------------------------------------------------------------


def _mixture_picker(client: ApiClient) -> list[whatif.Component]:
    """An evaluation mixture, or a table the user edits."""
    st.subheader("1 · The mixture")
    source = st.radio(
        "Where from?",
        [MIXTURE_SOURCE_EVAL, MIXTURE_SOURCE_CUSTOM],
        horizontal=True,
        label_visibility="collapsed",
    )

    if source == MIXTURE_SOURCE_EVAL:
        try:
            mixtures = client.mixtures()
        except (httpx.HTTPError, OSError) as error:
            st.error(unreachable_message(error, client.base_url))
            return []
        if not mixtures:
            st.warning("The server offers no mixtures.")
            return []
        labels = {f"{entry['id']} — {entry['name']}": entry for entry in mixtures}
        chosen = st.selectbox("Evaluation mixture", list(labels), key="mixture_choice")
        entry = labels[chosen]
        st.session_state["run_name"] = entry["id"]
        if entry.get("description"):
            st.caption(entry["description"])
        components = whatif.from_payload(entry.get("components") or [])
    else:
        st.session_state["run_name"] = "custom"
        edited = st.data_editor(
            st.session_state.get(
                "custom_rows",
                [
                    {"iupac_name": "hydrogen chloride", "concentration_pct": 11.5},
                    {"iupac_name": "oxidane", "concentration_pct": 88.5},
                ],
            ),
            num_rows="dynamic",
            width="stretch",
            column_config={
                "iupac_name": st.column_config.TextColumn(
                    "Component (IUPAC name)",
                    help="The systematic name. A name the resolver does not know is reported, "
                    "not guessed at.",
                ),
                "concentration_pct": st.column_config.NumberColumn(
                    "Concentration (% w/w)", min_value=0.0, max_value=100.0, step=0.1
                ),
            },
            key="component_editor",
        )
        st.session_state["custom_rows"] = edited
        components = whatif.from_payload(list(edited))

    if components:
        st.caption(
            " · ".join(
                f"{component.label} {component.concentration_pct}%" for component in components
            )
            + f"  —  total {whatif.total(components):g}%"
        )
    return components


# ------------------------------------------------------------------------------------------
# Running, and watching
# ------------------------------------------------------------------------------------------


def _run_section(
    client: ApiClient, components: list[whatif.Component], health: dict[str, Any]
) -> None:
    """The button, the live progress table, and the status banner."""
    st.subheader("2 · Generate")
    busy = bool(health.get("busy"))
    disabled = busy or not components
    if busy:
        st.info("The server is busy with another run; the button is disabled until it is free.")

    if st.button("Generate SDS", type="primary", disabled=disabled):
        _stream_run(client, components)

    progress: RunProgress | None = st.session_state.get("progress")
    if progress is not None and progress.nodes:
        with st.expander("Run progress", expanded=not st.session_state.get("document")):
            st.dataframe(progress.rows(), width="stretch", hide_index=True)
            if progress.sections_ready:
                st.caption(
                    f"{len(progress.sections_ready)} of 16 sections written: "
                    + ", ".join(str(number) for number in sorted(progress.sections_ready))
                )
        if progress.error:
            st.error(progress.error)

    if progress is not None and progress.finished is not None:
        _banner(progress)


def _stream_run(client: ApiClient, components: list[whatif.Component]) -> None:
    """Call /sds/stream and redraw the progress table as each event arrives."""
    progress = RunProgress()
    st.session_state["progress"] = progress
    st.session_state["document"] = None
    name = str(st.session_state.get("run_name", "mixture"))

    status = st.status("Running the graph…", expanded=True)
    table = status.empty()
    try:
        for event, payload in client.stream_sds(whatif.payload(components), name=name):
            progress.apply(event, payload)
            table.dataframe(progress.rows(), width="stretch", hide_index=True)
    except (httpx.HTTPError, OSError) as error:
        status.update(label="The run could not be reached", state="error")
        st.error(unreachable_message(error, client.base_url))
        return

    if progress.document is not None:
        st.session_state["document"] = progress.document
    verdict = (progress.finished or {}).get("status", "unknown")
    status.update(
        label=f"Run finished — {verdict}",
        state="complete" if verdict == "approved" else "error",
        expanded=False,
    )


def _banner(progress: RunProgress) -> None:
    """The verdict, in L5's own words."""
    banner = banner_for(progress.finished, st.session_state.get("document"))
    box = {"success": st.success, "warning": st.warning, "error": st.error}[banner.level]
    box(banner.headline)
    for line in banner.components:
        st.warning(line)
    if banner.reasons:
        with st.expander(f"Why it needs review ({len(banner.reasons)} reason(s))", expanded=True):
            for reason in banner.reasons:
                st.markdown(f"- {reason}")


# ------------------------------------------------------------------------------------------
# The finished sheet
# ------------------------------------------------------------------------------------------


def _results(document: dict[str, Any]) -> None:
    """The sheet, the Why? view, the data gaps and the verification report."""
    import json

    st.subheader("3 · The safety data sheet")
    payload = document_payload(document)
    markdown = str(document.get("markdown", ""))
    run_id = str(document.get("run_id", ""))
    name = str(document.get("name") or "sds")

    left, right = st.columns(2)
    left.download_button(
        "Download JSON",
        data=json.dumps(payload, indent=2, ensure_ascii=False),
        file_name=f"{name}.json",
        mime="application/json",
    )
    right.download_button(
        "Download Markdown", data=markdown, file_name=f"{name}.md", mime="text/markdown"
    )
    st.caption(f"run id `{run_id}` — fetchable again from `/runs/{run_id}`")

    sheet, why, gaps, verification = st.tabs(
        ["Sheet", "Why? (derivations)", "Data gaps", "Verification L0–L5"]
    )
    with sheet:
        st.markdown(markdown)
    with why:
        _why(payload)
    with gaps:
        rows = gap_rows(payload.get("data_gaps") or [])
        st.caption(
            "What is missing, what it costs the classification, and how to close it. Nothing "
            "in the sheet was guessed to fill one of these."
        )
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.success("No data gap was recorded for this mixture.")
    with verification:
        _verification(payload.get("verification") or {})


def _why(payload: dict[str, Any]) -> None:
    """One block per hazard: the rule, the computation, the inputs, the citation, the margin."""
    views = hazard_views(payload.get("derivations") or [])
    if not views:
        st.info("The mixture is not classified for any hazard, so nothing was derived.")
        return
    st.caption(
        "Every hazard, with the rule that assigned it and how far the result sits from the "
        "threshold that decided it. Each margin carries its own unit."
    )
    for view in views:
        with st.expander(view.title):
            st.markdown(
                f"- **Rule:** `{view.rule_id}`\n"
                f"- **Computation:** {view.computation}\n"
                f"- **Margin to threshold:** {view.margin}\n"
                f"- **Confidence:** {view.confidence}\n"
                f"- **Citation:** {view.citation}"
            )
            rows = input_rows(view)
            if rows:
                st.dataframe(rows, width="stretch", hide_index=True)


def _verification(verification: dict[str, Any]) -> None:
    """The L5 checks and every L0 to L5 finding."""
    status = str(verification.get("status", "unknown"))
    st.metric("L5 status", status)
    checks = check_rows(verification)
    if checks:
        st.markdown("**L5 compliance checks**")
        st.dataframe(checks, width="stretch", hide_index=True)
    issues = issue_rows(verification)
    st.markdown(f"**Findings, L0 to L5** — {len(issues)}")
    if issues:
        st.dataframe(issues, width="stretch", hide_index=True)
    else:
        st.success("No finding at any layer.")
    notes = verification.get("llm_notes") or []
    if notes:
        st.markdown("**Model review notes** (notes only; they move no verdict)")
        for note in notes:
            st.markdown(f"- {note}")


# ------------------------------------------------------------------------------------------
# What-if
# ------------------------------------------------------------------------------------------


def _whatif(client: ApiClient, components: list[whatif.Component]) -> None:
    """Move one concentration, let another absorb it, and ask /classify what changed."""
    st.subheader("4 · Concentration what-if")
    movable = [
        index
        for index, component in enumerate(components)
        if component.concentration_pct is not None
    ]
    if len(movable) < 2:
        st.info("Two components with concentrations are needed to rebalance one against another.")
        return

    st.caption(
        "The concentrations must sum to 100 %, so moving one means another gives way. Pick "
        "which. Every classification below comes from `POST /classify` — the rule engine "
        "alone, no agents and no model."
    )
    labels = {components[index].label: index for index in movable}
    moving_label = st.selectbox("Move", list(labels), key="whatif_moving")
    moving = labels[moving_label]

    others = {components[index].label: index for index in movable if index != moving}
    default = whatif.default_absorber(components, moving)
    default_label = components[default].label if default is not None else next(iter(others))
    absorber_label = st.selectbox(
        "Absorbed by",
        list(others),
        index=list(others).index(default_label) if default_label in others else 0,
        key="whatif_absorber",
        help="Water by default where there is any: it is what a formulator tops up with.",
    )
    absorber = others[absorber_label]

    low, high = whatif.slider_bounds(components, moving, absorber)
    current = components[moving].concentration_pct or 0.0
    value = st.slider(
        f"{moving_label} (% w/w)",
        min_value=float(low),
        max_value=float(high),
        value=float(current),
        step=whatif.STEP_PCT,
        key="whatif_value",
        help=f"Stops at {high:g} %, where {absorber_label} would reach 0 %.",
    )

    moved = whatif.rebalance(components, moving, value, absorber)
    st.caption(
        " · ".join(f"{component.label} {component.concentration_pct:g}%" for component in moved)
        + f"  —  total {whatif.total(moved):g}%  ·  {absorber_label} absorbs the difference"
    )

    try:
        original = _classify_cached(client, whatif.payload(components))
        current_answer = _classify_cached(client, whatif.payload(moved))
    except (httpx.HTTPError, OSError) as error:
        st.error(unreachable_message(error, client.base_url))
        return

    before = whatif.codes_of(original)
    after = whatif.codes_of(current_answer)
    changes = whatif.compare_codes(before, after, whatif.margins_of(current_answer))
    st.dataframe(
        [
            {
                "": change.icon,
                "H-code": change.h_code,
                "at this concentration": change.state,
                "margin": change.margin or "—",
            }
            for change in changes
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Original: {' '.join(before) or 'none'} · now: {' '.join(after) or 'none'} · "
        f"{current_answer.get('elapsed_ms', 0):.1f} ms per classification"
    )

    _sweep(client, components, moving, absorber, moving_label, low, high)


def _sweep(
    client: ApiClient,
    components: list[whatif.Component],
    moving: int,
    absorber: int | None,
    moving_label: str,
    low: float,
    high: float,
) -> None:
    """Classify the whole slider range and show where each hazard switches.

    One ``/classify`` per step, which is milliseconds each; the answers are cached, so a
    second sweep over the same range is free.
    """
    step = st.select_slider(
        "Sweep step (% w/w)", options=[0.5, 1.0, 2.0, 5.0], value=1.0, key="sweep_step"
    )
    if not st.button(f"Sweep {moving_label} from {low:g} % to {high:g} %"):
        return
    try:
        points, switches = whatif.sweep(
            lambda mixture: _classify_cached(client, mixture),
            components,
            moving,
            absorber,
            low=low,
            high=high,
            step=float(step),
        )
    except (httpx.HTTPError, OSError) as error:
        st.error(unreachable_message(error, client.base_url))
        return

    st.caption(f"{len(points)} classifications from the rule engine, one per step.")
    if switches:
        st.dataframe(
            [
                {
                    "H-code": point.h_code,
                    "change": point.state,
                    "between": f"{point.previous_pct:g} % and {point.at_pct:g} %",
                }
                for point in switches
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No hazard switched anywhere in this range.")
    st.dataframe(
        [
            {f"{moving_label} (%)": value, "H-codes": " ".join(codes) or "none"}
            for value, codes in points
        ],
        width="stretch",
        hide_index=True,
    )


@st.cache_data(show_spinner=False, max_entries=512)
def _classify_cached(_client: ApiClient, mixture: dict[str, Any]) -> dict[str, Any]:
    """One classification, cached per mixture so dragging the slider back is instant.

    The cache is keyed on the mixture alone: the same components always classify the same way,
    because the engine is deterministic. The leading underscore keeps the client itself out of
    the key, as Streamlit requires for an unhashable argument.
    """
    return _client.classify(mixture)


if __name__ == "__main__":  # pragma: no cover - Streamlit runs the module as a script
    main()
