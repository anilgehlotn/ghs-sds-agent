"""The HTML fragments the dark theme is built from.

They are pure string builders, so they are tested directly rather than through a rendered
page. What matters here is not how they look but what they refuse to say: a value the run did
not determine must come out hatched, never as a zero or an empty bar, and every caller's text
must be escaped before it reaches the page.
"""

from sds_agent.ui import style


def test_a_tile_shows_its_label_and_its_big_number() -> None:
    """The small label and the value, in the tone asked for."""
    html = style.tile_html(style.Tile(label="H-codes", value="3", tone="danger", sub="H314"))

    assert "H-codes" in html
    assert ">3</div>" in html
    assert style.DANGER in html
    assert "H314" in html
    assert "sds-hatch" not in html


def test_a_tile_with_no_value_is_hatched_rather_than_zero() -> None:
    """The one thing the dashboard must not do: print 0 for "not determined"."""
    html = style.tile_html(style.Tile(label="Signal word", value=None))

    assert "sds-hatch" in html
    assert "0" not in html.replace("sds-tile", "")


def test_a_tile_escapes_what_it_is_given() -> None:
    """Values come from an API response; none of them may become markup."""
    html = style.tile_html(style.Tile(label="x", value="<b>&</b>"))

    assert "<b>" not in html
    assert "&lt;b&gt;&amp;&lt;/b&gt;" in html


def test_a_bar_without_a_margin_is_hatched_over_its_full_width() -> None:
    """An unknown margin reads as unknown, not as "right at the threshold"."""
    html = style.bar_html("H290 — this rule reports no margin", None, "unknown")

    assert "width:100%" in html
    assert "repeating-linear-gradient" in html


def test_a_bar_with_a_margin_is_filled_to_that_fraction_and_clamped() -> None:
    """The fill is a length within one unit group; the sentence beside it is the figure."""
    assert "width:40.0%" in style.bar_html("H314 — 40 % above", 0.4, "danger")
    assert "width:100.0%" in style.bar_html("H314 — 750 % above", 7.5, "danger")


def test_a_bar_prints_the_whole_label_with_its_h_code_set_apart() -> None:
    """No bar carries a bare number: the H-code leads and the wording follows."""
    label = "H317 — 0.4 percentage points above the 0.1 % w/w cut-off"
    html = style.bar_html(label, 1.0, "danger")

    assert "H317" in html
    assert "0.4 percentage points above the 0.1 % w/w cut-off" in html
    assert style.DANGER in html


def test_a_group_heading_says_what_a_full_bar_means() -> None:
    """The scale is stated on the group, since each unit is scaled against its own largest."""
    html = style.group_html(
        "Measured in percentage points — a full bar is the largest of them, +39.9",
        [
            style.bar_html(
                "H317 — 39.9 percentage points above the 0.1 % w/w cut-off", 1.0, "danger"
            )
        ],
    )

    assert "a full bar is the largest of them, +39.9" in html
    assert "sds-group-head" in html


def test_a_pill_carries_the_tone_it_was_given() -> None:
    """The verdict's colour comes from the verdict, and from nothing else."""
    assert style.OK in style.pill_html("approved", "ok")
    assert style.DANGER in style.pill_html("needs review", "danger")


def test_an_unknown_tone_falls_back_to_neutral_rather_than_raising() -> None:
    """A state the UI has not seen is drawn plainly, not guessed at."""
    assert style.colour("something new") == style.NEUTRAL


def test_a_step_row_carries_a_dot_in_the_state_colour() -> None:
    """One slim row per agent step."""
    html = style.step_html("hazard_agent", "done", "wrote 4 sections", "ok")

    assert "hazard_agent" in html
    assert "wrote 4 sections" in html
    assert style.OK in html


def test_the_gauge_arc_is_clamped_but_the_figure_is_not() -> None:
    """A margin past the end of the dial fills it; the text still says what it was."""
    full = style.gauge_html(250.0, "H314", "danger")

    assert 'stroke-dashoffset="0.00"' in full
    assert "H314" in full


def test_the_gauge_is_empty_at_a_margin_of_zero() -> None:
    """Right on the threshold draws no arc at all."""
    html = style.gauge_html(0.0, "H315", "danger")
    length = f"{3.14159265 * 76.0:.2f}"

    assert f'stroke-dashoffset="{length}"' in html


def test_the_svg_font_has_no_double_quotes_to_break_the_attribute() -> None:
    """The stack is inlined into an SVG attribute, so it cannot contain its own delimiter."""
    assert '"' not in style.SVG_FONT
    assert "Inter" in style.SVG_FONT


def test_the_stylesheet_is_one_block_with_the_fixed_palette_in_it() -> None:
    """All of the CSS is here, injected once; the accents keep their fixed meanings."""
    for shade in (style.PAGE_BG, style.CARD_BG, style.DANGER, style.WARNING, style.OK):
        assert shade in style.CSS
    assert "@import" not in style.CSS, "a webfont import would break the offline demo"
