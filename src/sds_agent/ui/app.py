"""The Streamlit UI: run a mixture, watch it, read the sheet, ask why, move a slider.

**The UI displays and nothing else.** It classifies nothing, computes no margin and decides no
status: every figure on every screen arrived from `/health`, `/mixtures`, `/classify`,
`/sds/stream` or `/runs/{id}`. Where a number would have to be derived, it is read from the
API's own answer instead — the margins are formatted by the renderer's own `margin_text`, the
status banner repeats L5's verdict and reasons, and the what-if panel sends concentrations and
shows what came back.

The look is a dark dashboard: cards of tiles, a small muted label above each big number, and
one fixed meaning per colour (orange-red blocking, yellow undetermined, green verified, white
neutral, grey hatching for a value the run did not determine). All of it lives in
:mod:`sds_agent.ui.style`, injected once below; this module decides layout and nothing about
appearance. A figure the API did not send is drawn hatched rather than as a zero.

Run it with ``uv run sds-agent ui``, which needs ``uv run sds-agent serve`` in another
terminal.
"""

from typing import Any

import httpx
import streamlit as st

from sds_agent.ui import style, whatif
from sds_agent.ui.client import ApiClient, unreachable_message
from sds_agent.ui.data import (
    DEMO_FAILURE_NOTICE,
    NODE_TONES,
    PUBLIC_DEMO_NOTICE,
    SIGNAL_WORD_TONES,
    STATUS_TONES,
    TEMPLATE_ONLY_NOTICE,
    RunProgress,
    banner_for,
    check_rows,
    data_gap_count,
    dial_figure,
    document_payload,
    dominant_unit,
    failure_notice,
    gap_rows,
    h_codes_of,
    has_live_provider,
    hazard_views,
    input_rows,
    issue_rows,
    margin_groups,
    margin_label,
    not_determined_count,
    provider_rows,
    signal_word_of,
    tightest_margin,
)
from sds_agent.ui.style import Tile

PAGE_TITLE = "GHS SDS agent"
MIXTURE_SOURCE_EVAL = "An evaluation mixture"
MIXTURE_SOURCE_CUSTOM = "Enter components"


def main() -> None:
    """Draw the whole page."""
    st.set_page_config(page_title=PAGE_TITLE, page_icon="🧪", layout="wide")
    style.inject()
    client = ApiClient()
    st.title("🧪 GHS Safety Data Sheet agent")
    st.caption(
        "The classification is deterministic and comes from the rule engine. This page only "
        "displays what the API returns — it classifies nothing itself."
    )

    health = _sidebar(client)
    _demo_notice(health)
    _summary(st.session_state.get("progress"), st.session_state.get("document"))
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


def _demo_notice(health: dict[str, Any]) -> None:
    """On the hosted demo, say what runs here and what does not — before anything else.

    Driven by ``/health``, not by this process's own environment: the UI and the API are two
    processes and only one of them has the settings, so asking the server is the only way the
    notice can be true. The provider table under it carries variable names and a yes/no and
    never a key, which is what makes it safe to show to the public at all.
    """
    if not health:
        return
    if health.get("public_demo"):
        st.info(PUBLIC_DEMO_NOTICE, icon=":material/public:")
        rows = provider_rows(health)
        if rows:
            with st.expander(
                f"Providers configured on this server ({len(rows)} link(s) in the chain)"
            ):
                st.caption(
                    "Names and whether a key is set. No key, and no part of one, is ever "
                    "sent to this page."
                )
                st.dataframe(rows, width="stretch", hide_index=True)
    if not has_live_provider(health):
        st.warning(TEMPLATE_ONLY_NOTICE, icon=":material/edit_note:")


# ------------------------------------------------------------------------------------------
# The top row of tiles
# ------------------------------------------------------------------------------------------


def _summary(progress: RunProgress | None, document: dict[str, Any] | None) -> None:
    """Status, signal word, H-code count, undetermined fields, data gaps.

    Drawn only once a run has reported: before that there are no figures, and a row of tiles
    reading zero would be a claim about a mixture nobody has classified yet. Each tile is
    hatched when the run gave no value for it.
    """
    if progress is None or progress.finished is None:
        return

    status = str((progress.finished or {}).get("status", "")) or None
    signal_word = signal_word_of(document)
    codes = h_codes_of(document)
    undetermined = not_determined_count(document)
    gaps = data_gap_count(document)

    tiles = [
        Tile(
            label="L5 status",
            value=status.replace("_", " ") if status else None,
            tone=STATUS_TONES.get(status or "", "unknown"),
            sub="the verification verdict",
            small=True,
        ),
        Tile(
            label="Signal word",
            value=signal_word,
            tone=SIGNAL_WORD_TONES.get((signal_word or "").casefold(), "neutral"),
            sub="from the label the engine built",
            small=True,
        ),
        Tile(
            label="H-codes",
            value=str(len(codes)) if document else None,
            tone="danger" if codes else "neutral",
            sub=" ".join(codes) if codes else "none assigned",
        ),
        Tile(
            label="Not determined",
            value=str(undetermined) if undetermined is not None else None,
            tone="warning" if undetermined else "neutral",
            sub="fields the run could not fill",
        ),
        Tile(
            label="Data gaps",
            value=str(gaps) if document else None,
            tone="warning" if gaps else "ok",
            sub="recorded, never guessed at",
        ),
    ]
    st.markdown(style.tiles_html(tiles), unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------
# Choosing a mixture
# ------------------------------------------------------------------------------------------


def _mixture_picker(client: ApiClient) -> list[whatif.Component]:
    """An evaluation mixture, or a table the user edits."""
    st.subheader("1 · The mixture")
    with st.container(border=True):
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
                        help="The systematic name. A name the resolver does not know is "
                        "reported, not guessed at.",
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


def _step_rows(progress: RunProgress) -> str:
    """The live progress as slim rows with a coloured status dot.

    The dot's colour comes from the state the stream reported and from nothing else; a state
    the UI does not recognise is drawn grey rather than assumed to be success.
    """
    rows = []
    for node in progress.nodes.values():
        detail = node.message
        if node.sections:
            detail = f"sections {', '.join(str(number) for number in sorted(node.sections))}" + (
                f" — {detail}" if detail else ""
            )
        if node.attempts > 1:
            detail = f"attempt {node.attempts}" + (f" — {detail}" if detail else "")
        rows.append(
            style.step_html(node.node, node.label, detail, NODE_TONES.get(node.state, "unknown"))
        )
    return style.steps_html(rows)


def _run_section(
    client: ApiClient, components: list[whatif.Component], health: dict[str, Any]
) -> None:
    """The button, the live progress rows, and the status banner.

    A run that produced nothing is drawn as one line and nothing else. On the public demo
    that line is the only thing said about it; locally it is the real reason, and the rows
    stay up because the person reading them is debugging.
    """
    st.subheader("2 · Generate")
    demo = bool(health.get("public_demo"))
    busy = bool(health.get("busy"))
    disabled = busy or not components
    with st.container(border=True):
        if busy:
            st.info("The server is busy with another run; the button is disabled until it is free.")

        if st.button("Generate SDS", type="primary", disabled=disabled):
            _stream_run(client, components, demo=demo)

        progress: RunProgress | None = st.session_state.get("progress")
        if progress is None:
            return

        notice = failure_notice(progress, public_demo=demo) if progress.done else ""
        if notice:
            st.error(notice, icon=":material/error_outline:")
        # Reset on the demo: a visitor given the calm line has no use for eight rows of
        # internal step names, and leaving them up would contradict a line that says only
        # "try again shortly". A local reader keeps them, because that is the diagnosis.
        if progress.nodes and not (notice and demo):
            st.markdown(_step_rows(progress), unsafe_allow_html=True)
            if progress.sections_ready:
                st.caption(
                    f"{len(progress.sections_ready)} of 16 sections written: "
                    + ", ".join(str(number) for number in sorted(progress.sections_ready))
                )
            if progress.error and not demo:
                st.error(progress.error)

        if progress.finished is not None and not notice:
            _banner(progress)


def _stream_run(
    client: ApiClient, components: list[whatif.Component], *, demo: bool = False
) -> None:
    """Call /sds/stream and redraw the progress rows as each event arrives."""
    progress = RunProgress()
    st.session_state["progress"] = progress
    st.session_state["document"] = None
    name = str(st.session_state.get("run_name", "mixture"))

    status = st.status("Running the graph…", expanded=True)
    live = status.empty()
    try:
        for event, payload in client.stream_sds(whatif.payload(components), name=name):
            progress.apply(event, payload)
            live.markdown(_step_rows(progress), unsafe_allow_html=True)
    except (httpx.HTTPError, OSError) as error:
        status.update(label="The run could not be reached", state="error")
        # ``unreachable_message`` names the command that starts the server and the exception
        # class, which is right for the two-process local setup it was written for and wrong
        # on the demo: there is one container, a visitor starts nothing, and an exception
        # class name is the kind of internal this page undertakes not to print.
        st.error(
            DEMO_FAILURE_NOTICE if demo else unreachable_message(error, client.base_url),
            icon=":material/error_outline:",
        )
        return

    if progress.document is not None:
        st.session_state["document"] = progress.document
    # ``RunProgress.status`` answers with one of the three outcomes and never with
    # "unknown": a label reading "Run finished — unknown" is what this said when the chain
    # raised instead of falling back, and it told a reader nothing they could use.
    verdict = progress.status
    status.update(
        label="Run failed" if progress.failed else f"Run finished — {verdict}",
        state="complete" if verdict == "approved" else "error",
        expanded=False,
    )
    if progress.document is not None:
        # The top row of tiles is drawn above this section, so it was already drawn — empty —
        # before the first event arrived. One rerun redraws the page from the finished
        # document that is now in the session, which is where every figure on it comes from.
        st.rerun()


def _banner(progress: RunProgress) -> None:
    """The verdict, in L5's own words, as a coloured pill above its reasons."""
    document = st.session_state.get("document")
    banner = banner_for(progress.finished, document)
    status = str((progress.finished or {}).get("status", "")) or "unknown"
    tone = STATUS_TONES.get(status, "unknown")
    st.markdown(
        style.pill_tile_html("Verdict", status.replace("_", " "), tone, banner.headline),
        unsafe_allow_html=True,
    )
    for line in banner.components:
        st.warning(line)
    if banner.reasons:
        with st.expander(f"Why it needs review ({len(banner.reasons)} reason(s))", expanded=True):
            for reason in banner.reasons:
                st.markdown(f"- {reason}")
    _hazard_card(document)


def _hazard_card(document: dict[str, Any] | None) -> None:
    """Each classified hazard as a bar, grouped by the unit its margin is measured in.

    The groups matter. A margin in percentage points is a concentration difference, one in
    per cent of threshold is a ratio, and one in per cent of estimate runs the other way —
    drawing all three to a single scale would invite the reader to compare lengths that mean
    different things. Each group is therefore scaled against its own largest margin, and the
    heading says so, so what a full bar means is stated rather than guessed at.
    """
    derivations = document_payload(document).get("derivations") or []
    if not derivations:
        return
    groups, missing = margin_groups(derivations)
    st.markdown("**Hazards and how far each sits from its threshold**")
    with st.container(border=True):
        for group in groups:
            heading = (
                f"Measured in {group.unit_words} — a full bar is the largest of them, "
                f"{group.full_label}"
            )
            st.markdown(
                style.group_html(
                    heading,
                    [style.bar_html(bar.label, bar.fraction, bar.tone) for bar in group.bars],
                ),
                unsafe_allow_html=True,
            )
        if missing:
            st.markdown(
                style.group_html(
                    "No numeric margin — drawn hatched, not as zero",
                    [style.bar_html(bar.label, None, "unknown") for bar in missing],
                ),
                unsafe_allow_html=True,
            )
        st.markdown(
            style.source_html(
                "Every figure is the margin the API returned, in the unit it returned it in. "
                "Margins in different units measure different quantities and are never "
                "compared or scaled against one another."
            ),
            unsafe_allow_html=True,
        )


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

    with st.container(border=True):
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
        prose = str((payload.get("manifest") or {}).get("prose", ""))
        if prose:
            # The manifest's own words, not the UI's: the sheet below says the same sentence
            # under the same label, and two wordings for one fact is how a reader ends up
            # unsure which of them to believe.
            st.warning(f"Prose: {prose}", icon=":material/edit_note:")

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
                "What is missing, what it costs the classification, and how to close it. "
                "Nothing in the sheet was guessed to fill one of these."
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
                f"- **Margin to threshold:** {view.margin_label}\n"
                f"- **Confidence:** {view.confidence}"
            )
            st.markdown(style.source_html(f"Source — {view.citation}"), unsafe_allow_html=True)
            rows = input_rows(view)
            if rows:
                st.dataframe(rows, width="stretch", hide_index=True)


def _verification(verification: dict[str, Any]) -> None:
    """The L5 checks and every L0 to L5 finding."""
    status = str(verification.get("status", "unknown"))
    st.markdown(
        style.pill_tile_html(
            "L5 status", status.replace("_", " "), STATUS_TONES.get(status, "unknown")
        ),
        unsafe_allow_html=True,
    )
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

    with st.container(border=True):
        st.caption(
            "The concentrations must sum to 100 %, so moving one means another gives way. Pick "
            "which. Every classification below comes from `POST /classify` — the rule engine "
            "alone, no agents and no model."
        )
        labels = {components[index].label: index for index in movable}
        picker, absorb = st.columns(2)
        with picker:
            moving_label = st.selectbox("Move", list(labels), key="whatif_moving")
        moving = labels[moving_label]

        others = {components[index].label: index for index in movable if index != moving}
        default = whatif.default_absorber(components, moving)
        default_label = components[default].label if default is not None else next(iter(others))
        with absorb:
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
        # The margin column carries the whole sentence, not the figure: a number in a cell
        # headed "margin" says neither what it measures nor what it is measured against.
        labels = {
            str(row.get("h_code")): margin_label(row)
            for row in current_answer.get("derivations") or []
        }
        changes = whatif.compare_codes(before, after, labels)

        figure, dial = st.columns([1, 1])
        with figure:
            st.markdown(
                style.tiles_html(
                    [
                        Tile(
                            label="H-codes at this concentration",
                            value=str(len(after)),
                            tone="danger" if after else "neutral",
                            sub=" ".join(after) or "none assigned",
                        )
                    ]
                ),
                unsafe_allow_html=True,
            )
        with dial:
            _margin_gauge(current_answer)

        st.dataframe(
            [
                {
                    "": change.icon,
                    "H-code": change.h_code,
                    "at this concentration": change.state,
                    "margin, with its unit and threshold": change.margin or "—",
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


def _margin_gauge(answer: dict[str, Any]) -> None:
    """The tightest margin as a dial — within one unit, and saying which unit that is.

    Only derivations sharing a unit are ranked against each other: "tightest" has no meaning
    across units, because a margin of 0.4 percentage points and one of +130 % of threshold
    are not two sizes of the same thing. The unit shown is the one most of this answer's
    derivations use, the dial is scaled against the largest margin in that unit, and both
    facts are printed under it. Rules that report no margin are skipped.
    """
    derivations = answer.get("derivations") or []
    unit = dominant_unit(derivations)
    if unit is None:
        if derivations:
            st.markdown(
                style.source_html(
                    "No derivation in this answer reports a numeric margin, so there is no "
                    "dial to draw."
                ),
                unsafe_allow_html=True,
            )
        return
    row = tightest_margin(derivations, unit=unit)
    if row is None:  # pragma: no cover - dominant_unit only names a unit that has rows
        return
    groups, _ = margin_groups(derivations)
    group = next(one for one in groups if one.unit == unit)
    margin = float(row["margin_pct"])
    st.markdown(
        style.gauge_html(
            margin, dial_figure(row), "danger", maximum=group.full or style.GAUGE_FULL
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        style.source_html(
            f"Tightest of the {len(group.bars)} margin(s) measured in {group.unit_words} — "
            f"{margin_label(row)}. A full dial is the largest of them, {group.full_label}."
        ),
        unsafe_allow_html=True,
    )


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
