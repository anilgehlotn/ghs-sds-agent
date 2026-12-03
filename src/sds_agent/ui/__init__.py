"""The Streamlit UI, and the parts of it that can be tested without Streamlit.

``app.py`` draws the page; ``data.py`` and ``whatif.py`` hold everything else, so the SSE
parsing, the what-if rebalancing and the row building are ordinary functions with ordinary
tests. ``client.py`` is the only thing that talks to the API, and the UI gets every figure it
shows from there. ``style.py`` holds the whole dark theme — the one stylesheet and the HTML
fragments it styles — so nothing about appearance is spread through the page.
"""

from sds_agent.ui.client import API_ENV_VAR, DEFAULT_API_URL, ApiClient, api_url
from sds_agent.ui.data import (
    Banner,
    MarginBar,
    MarginGroup,
    NodeProgress,
    RunProgress,
    SseDecoder,
    banner_for,
    check_rows,
    classification_of,
    component_warnings,
    data_gap_count,
    dial_figure,
    document_payload,
    dominant_unit,
    gap_rows,
    h_codes_of,
    hazard_views,
    input_rows,
    issue_rows,
    margin_groups,
    margin_label,
    margin_unit_of,
    not_determined_count,
    parse_frame,
    signal_word_of,
    threshold_limit,
    tightest_margin,
    verification_of,
)
from sds_agent.ui.style import Tile

__all__ = [
    "API_ENV_VAR",
    "DEFAULT_API_URL",
    "ApiClient",
    "Banner",
    "MarginBar",
    "MarginGroup",
    "NodeProgress",
    "RunProgress",
    "SseDecoder",
    "Tile",
    "api_url",
    "banner_for",
    "check_rows",
    "classification_of",
    "component_warnings",
    "data_gap_count",
    "dial_figure",
    "document_payload",
    "dominant_unit",
    "gap_rows",
    "h_codes_of",
    "hazard_views",
    "input_rows",
    "issue_rows",
    "margin_groups",
    "margin_label",
    "margin_unit_of",
    "not_determined_count",
    "parse_frame",
    "signal_word_of",
    "threshold_limit",
    "tightest_margin",
    "verification_of",
]
