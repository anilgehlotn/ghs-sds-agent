"""The dark dashboard look: one stylesheet, injected once, plus the HTML it styles.

Everything visual lives here so that :mod:`sds_agent.ui.app` stays a page layout and nothing
else. Two kinds of thing are in this module:

* :data:`CSS` and :func:`inject`, which restyle the widgets Streamlit draws for us — buttons,
  dropdowns, sliders, tabs, dataframes, the bordered containers that serve as cards.
* small pure functions that return a fragment of HTML — a tile, a pill, a hazard bar, a
  progress row, a gauge. They take values and return markup; **they never decide what a value
  is**. A tone is chosen from a status the API already reported, and a missing value is drawn
  as a hatched tile rather than as a zero, because a UI that printed 0 for "unknown" would be
  stating something the API did not say.

The font stack asks for Inter and falls back to the system sans-serif, with no webfont import:
the page has to look right on a machine with no network, which is the machine the demo runs on.
"""

from dataclasses import dataclass
from html import escape

# ------------------------------------------------------------------------------------------
# Tokens
# ------------------------------------------------------------------------------------------

PAGE_BG = "#0b0b0c"
CARD_BG = "#1a1a1c"
CARD_BG_HI = "#222224"
CARD_BORDER = "#2a2a2d"
LABEL = "#9a9a9f"
TEXT = "#f4f4f6"

DANGER = "#F0441C"
"""Blocking: ``needs_review``, a failed check, a danger signal word."""

WARNING = "#FFD12B"
"""Not determined, retrying, advisory."""

OK = "#4CC98A"
"""Verification passed, a check that passed, a step that finished."""

NEUTRAL = TEXT
"""No judgement attached to the number."""

UNKNOWN = "#4a4a50"
"""Missing or unknown data, drawn hatched rather than coloured."""

FONT_STACK = (
    '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif'
)

SVG_FONT = FONT_STACK.replace('"', "'")
"""The same stack, safe to put inside a double-quoted SVG attribute."""

TONES: dict[str, str] = {
    "danger": DANGER,
    "warning": WARNING,
    "ok": OK,
    "neutral": NEUTRAL,
    "unknown": UNKNOWN,
}
"""The five fixed meanings. Nothing in the UI invents a sixth."""

HATCH = f"repeating-linear-gradient(45deg, {UNKNOWN} 0 6px, transparent 6px 12px)"
"""Grey diagonal hatching, for a value the run did not determine."""


def colour(tone: str) -> str:
    """The colour for a tone name, falling back to neutral for an unknown name."""
    return TONES.get(tone, NEUTRAL)


# ------------------------------------------------------------------------------------------
# The stylesheet
# ------------------------------------------------------------------------------------------

CSS = f"""
.stApp, [data-testid="stAppViewContainer"] {{
    background: {PAGE_BG};
    color: {TEXT};
    font-family: {FONT_STACK};
}}
[data-testid="stHeader"] {{ background: {PAGE_BG}; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    font-family: {FONT_STACK};
}}
/* Streamlit draws its chevrons and check marks as ligatures in an icon font. Setting a text
   font anywhere above them makes the ligature fail, and the page then prints the icon's name
   — "keyboard_double_arrow_left" — where the glyph should be. Put the icon font back. */
.stApp [data-testid="stIconMaterial"], .stApp span[class*="material-symbols"] {{
    font-family: "Material Symbols Rounded" !important;
}}
.block-container {{ padding-top: 2.2rem; max-width: 1500px; }}

h1 {{
    font-size: 2.0rem !important;
    font-weight: 650 !important;
    letter-spacing: -0.02em;
    color: {TEXT} !important;
}}
h2, h3 {{
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: {LABEL} !important;
    margin-top: 1.9rem !important;
}}
[data-testid="stCaptionContainer"], .stCaption, small {{ color: {LABEL} !important; }}

/* Bordered containers are the cards. */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: linear-gradient(180deg, {CARD_BG_HI} 0%, {CARD_BG} 100%);
    border: 1px solid {CARD_BORDER} !important;
    border-radius: 22px !important;
    padding: 1.4rem 1.6rem !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] {{
    background: #141416;
    box-shadow: none;
    border-radius: 16px !important;
    padding: 1rem 1.1rem !important;
}}

/* Pill buttons, and small round icon buttons. */
.stButton > button, .stDownloadButton > button {{
    border-radius: 999px !important;
    border: 1px solid {CARD_BORDER} !important;
    background: #26262a !important;
    color: {TEXT} !important;
    font-weight: 560;
    padding: 0.42rem 1.3rem !important;
    box-shadow: none !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: #3b3b41 !important;
    background: #2e2e33 !important;
}}
.stButton > button[kind="primary"] {{
    background: {DANGER} !important;
    border-color: {DANGER} !important;
    color: #fff !important;
}}
.stButton > button:disabled {{ opacity: 0.4; }}

/* Pill dropdowns and inputs. */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
[data-testid="stTextInput"] input {{
    border-radius: 999px !important;
    background: #16161a !important;
    border: 1px solid {CARD_BORDER} !important;
}}
div[data-baseweb="popover"] div {{ background: {CARD_BG} !important; }}
[data-testid="stRadio"] label {{ color: {LABEL} !important; }}

/* Slider in the accent colours. */
[data-testid="stSlider"] [role="slider"] {{ background: {TEXT} !important; }}
[data-testid="stSlider"] [data-baseweb="slider"] div[style*="background"] {{
    border-radius: 999px;
}}

/* Tabs as a pill group. */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    gap: 0.35rem;
    background: #141416;
    border-radius: 999px;
    padding: 0.3rem;
    border: 1px solid {CARD_BORDER};
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
    border-radius: 999px !important;
    padding: 0.3rem 1.05rem !important;
    color: {LABEL} !important;
    font-size: 0.86rem;
}}
[data-testid="stTabs"] [aria-selected="true"] {{
    background: #2b2b31 !important;
    color: {TEXT} !important;
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none; }}

/* Expanders as flat dark rows. */
[data-testid="stExpander"] {{
    border: 1px solid {CARD_BORDER} !important;
    border-radius: 16px !important;
    background: #141416 !important;
    overflow: hidden;
}}
[data-testid="stExpander"] summary {{ color: {TEXT} !important; font-weight: 540; }}

/* Tables: dark, borderless, muted headers. */
[data-testid="stDataFrame"], [data-testid="stTable"] {{
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid {CARD_BORDER};
}}

/* Streamlit's own status boxes, in our palette. */
[data-testid="stAlert"], [data-testid="stAlertContainer"], [data-testid="stNotification"] {{
    border-radius: 16px !important;
    border: 1px solid {CARD_BORDER} !important;
    background: #16161a !important;
    color: {TEXT} !important;
}}
[data-testid="stAlertContentSuccess"] {{ color: {OK} !important; }}
[data-testid="stAlertContentWarning"] {{ color: {WARNING} !important; }}
[data-testid="stAlertContentError"] {{ color: {DANGER} !important; }}
[data-testid="stAlertContentInfo"] {{ color: {LABEL} !important; }}

/* Sidebar. */
[data-testid="stSidebar"] {{
    background: #101012;
    border-right: 1px solid {CARD_BORDER};
}}
[data-testid="stMetricLabel"] {{ color: {LABEL} !important; }}
[data-testid="stMetricValue"] {{
    color: {TEXT} !important;
    font-weight: 620;
    letter-spacing: -0.02em;
}}

/* ---- our own fragments ---- */
.sds-tiles {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.9rem;
    margin: 0.2rem 0 0.4rem 0;
}}
.sds-tile {{
    background: linear-gradient(180deg, {CARD_BG_HI} 0%, {CARD_BG} 100%);
    border: 1px solid {CARD_BORDER};
    border-radius: 22px;
    padding: 1.15rem 1.3rem 1.25rem 1.3rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
    min-height: 128px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.sds-tile-label {{
    color: {LABEL};
    font-size: 0.72rem;
    font-weight: 560;
    letter-spacing: 0.09em;
    text-transform: uppercase;
}}
.sds-tile-value {{
    font-size: 2.35rem;
    font-weight: 640;
    line-height: 1.05;
    letter-spacing: -0.03em;
    margin-top: 0.55rem;
    word-break: break-word;
}}
.sds-tile-value.sds-small {{ font-size: 1.45rem; }}
.sds-tile-sub {{ color: {LABEL}; font-size: 0.74rem; margin-top: 0.5rem; }}
.sds-hatch {{
    margin-top: 0.6rem;
    height: 2.1rem;
    border-radius: 10px;
    background: {HATCH};
    border: 1px solid {CARD_BORDER};
}}
.sds-pill {{
    display: inline-block;
    border-radius: 999px;
    padding: 0.3rem 0.95rem;
    font-size: 0.86rem;
    font-weight: 620;
    letter-spacing: 0.01em;
}}
.sds-bars {{ display: flex; flex-direction: column; gap: 0.55rem; margin-top: 0.4rem; }}
.sds-bar-code {{ font-weight: 620; font-size: 0.95rem; }}
.sds-bar-track {{
    height: 0.62rem;
    border-radius: 999px;
    background: #121214;
    border: 1px solid {CARD_BORDER};
    overflow: hidden;
}}
.sds-bar-fill {{ height: 100%; border-radius: 999px; }}
.sds-bar-label {{ font-size: 0.84rem; margin-bottom: 0.28rem; }}
.sds-bar-code {{ font-weight: 650; }}
.sds-group {{ margin-top: 0.9rem; }}
.sds-group:first-child {{ margin-top: 0.2rem; }}
.sds-group-head {{
    color: {LABEL};
    font-size: 0.72rem;
    font-weight: 560;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}}
.sds-steps {{ display: flex; flex-direction: column; gap: 0.3rem; }}
.sds-step {{
    display: grid;
    grid-template-columns: 14px 1fr 86px;
    align-items: center;
    gap: 0.75rem;
    background: #141416;
    border: 1px solid {CARD_BORDER};
    border-radius: 14px;
    padding: 0.52rem 0.95rem;
    font-size: 0.86rem;
}}
.sds-dot {{ width: 9px; height: 9px; border-radius: 50%; }}
.sds-step-name {{ font-weight: 540; }}
.sds-step-detail {{ color: {LABEL}; font-weight: 400; }}
.sds-step-state {{ color: {LABEL}; font-size: 0.76rem; text-align: right; }}
.sds-source {{ color: {LABEL}; font-size: 0.78rem; line-height: 1.5; }}
.sds-gauge {{ display: flex; justify-content: center; padding: 0.2rem 0 0 0; }}
.sds-gauge svg {{ width: 230px !important; height: 142px !important; }}
.sds-gauge-caption {{ color: {LABEL}; font-size: 0.76rem; margin-top: -0.4rem; }}
"""


def inject() -> None:
    """Put the stylesheet on the page. Called once, at the top of the script.

    Streamlit is imported here rather than at module scope so the HTML builders below can be
    imported and tested without it.
    """
    import streamlit as st

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------
# Fragments
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tile:
    """One small label above one big number.

    ``value`` is ``None`` for a figure the run did not determine: the tile is then drawn
    hatched, and no number is shown in its place.
    """

    label: str
    value: str | None
    tone: str = "neutral"
    sub: str = ""
    small: bool = False


def tile_html(tile: Tile) -> str:
    """One tile. A ``None`` value becomes a hatched panel, never a zero."""
    label = f'<div class="sds-tile-label">{escape(tile.label)}</div>'
    sub = f'<div class="sds-tile-sub">{escape(tile.sub)}</div>' if tile.sub else ""
    if tile.value is None:
        return f'<div class="sds-tile">{label}<div class="sds-hatch"></div>{sub}</div>'
    size = " sds-small" if tile.small or len(tile.value) > 9 else ""
    value = (
        f'<div class="sds-tile-value{size}" style="color:{colour(tile.tone)}">'
        f"{escape(tile.value)}</div>"
    )
    return f'<div class="sds-tile">{label}{value}{sub}</div>'


def tiles_html(tiles: list[Tile]) -> str:
    """A row of tiles that wraps on a narrow screen."""
    return f'<div class="sds-tiles">{"".join(tile_html(one) for one in tiles)}</div>'


def pill_html(text: str, tone: str) -> str:
    """A coloured pill, for a status the API reported."""
    shade = colour(tone)
    ink = "#141416" if tone in {"warning", "ok"} else "#ffffff"
    return f'<span class="sds-pill" style="background:{shade};color:{ink}">{escape(text)}</span>'


def pill_tile_html(label: str, text: str, tone: str, sub: str = "") -> str:
    """A tile whose big value is a pill rather than a number."""
    sub_html = f'<div class="sds-tile-sub">{escape(sub)}</div>' if sub else ""
    return (
        '<div class="sds-tiles"><div class="sds-tile">'
        f'<div class="sds-tile-label">{escape(label)}</div>'
        f'<div style="margin-top:0.75rem">{pill_html(text, tone)}</div>'
        f"{sub_html}</div></div>"
    )


def bar_html(label: str, fraction: float | None, tone: str) -> str:
    """One hazard's margin as a labelled bar.

    ``label`` is the whole sentence — H-code, figure, unit and threshold — because a bar with
    a bare number beside it states nothing the reader can check. ``fraction`` is a length
    within one unit group and is never printed; ``None`` means the rule reported no margin at
    all, and the track is then hatched over its whole width, which says "no margin" where a
    bar of length zero would have said "right at the threshold".
    """
    if fraction is None:
        fill = f'<div class="sds-bar-fill" style="width:100%;background:{HATCH}"></div>'
    else:
        width = max(0.0, min(1.0, fraction)) * 100.0
        fill = (
            f'<div class="sds-bar-fill" style="width:{width:.1f}%;background:{colour(tone)}"></div>'
        )
    head, _, rest = escape(label).partition(" — ")
    return (
        "<div>"
        f'<div class="sds-bar-label">'
        f'<span class="sds-bar-code" style="color:{colour(tone)}">{head}</span>'
        f"{' — ' + rest if rest else ''}</div>"
        f'<div class="sds-bar-track">{fill}</div>'
        "</div>"
    )


def group_html(heading: str, rows: list[str]) -> str:
    """One unit's bars under a heading that says what a full bar means."""
    return (
        f'<div class="sds-group"><div class="sds-group-head">{escape(heading)}</div>'
        f'<div class="sds-bars">{"".join(rows)}</div></div>'
    )


def bars_html(rows: list[str]) -> str:
    """The hazard bars, stacked."""
    return f'<div class="sds-bars">{"".join(rows)}</div>'


def step_html(name: str, state: str, detail: str, tone: str) -> str:
    """One agent step: a coloured dot, the node's name, and the state the stream reported."""
    extra = f' <span class="sds-step-detail">— {escape(detail)}</span>' if detail else ""
    return (
        '<div class="sds-step">'
        f'<div class="sds-dot" style="background:{colour(tone)}"></div>'
        f'<div class="sds-step-name">{escape(name)}{extra}</div>'
        f'<div class="sds-step-state">{escape(state)}</div>'
        "</div>"
    )


def steps_html(rows: list[str]) -> str:
    """The progress rows, stacked."""
    return f'<div class="sds-steps">{"".join(rows)}</div>'


GAUGE_FULL = 100.0
"""Where the gauge's arc ends. A margin beyond it is drawn full and printed in full."""


def gauge_html(value: float, text: str, tone: str, maximum: float = GAUGE_FULL) -> str:
    """A half-circle gauge for one margin, with the API's own wording under it.

    The arc is clamped to ``maximum`` so a very large margin does not wrap round the dial; the
    figure under it is the unclamped one, so nothing is hidden by the clamp.
    """
    span = max(0.0, min(1.0, abs(value) / maximum if maximum else 0.0))
    radius, cx, cy = 76.0, 96.0, 96.0
    length = 3.14159265 * radius
    return (
        '<div class="sds-gauge"><svg viewBox="0 0 192 124" width="248" height="150" '
        'role="img" aria-label="margin to threshold">'
        f'<path d="M {cx - radius} {cy} A {radius} {radius} 0 0 1 {cx + radius} {cy}" '
        f'fill="none" stroke="#121214" stroke-width="15" stroke-linecap="round"/>'
        f'<path d="M {cx - radius} {cy} A {radius} {radius} 0 0 1 {cx + radius} {cy}" '
        f'fill="none" stroke="{colour(tone)}" stroke-width="15" stroke-linecap="round" '
        f'stroke-dasharray="{length:.2f}" '
        f'stroke-dashoffset="{length * (1.0 - span):.2f}"/>'
        f'<text x="{cx}" y="{cy - 18}" text-anchor="middle" fill="{TEXT}" '
        f'font-size="30" font-weight="650" font-family="{SVG_FONT}">{escape(text)}</text>'
        "</svg></div>"
    )


def source_html(text: str) -> str:
    """A citation or source line, in muted grey."""
    return f'<div class="sds-source">{escape(text)}</div>'
