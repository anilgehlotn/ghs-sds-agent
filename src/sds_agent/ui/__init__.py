"""The Streamlit UI, and the parts of it that can be tested without Streamlit.

``app.py`` draws the page; ``data.py`` and ``whatif.py`` hold everything else, so the SSE
parsing, the what-if rebalancing and the row building are ordinary functions with ordinary
tests. ``client.py`` is the only thing that talks to the API, and the UI gets every figure it
shows from there.
"""

from sds_agent.ui.client import API_ENV_VAR, DEFAULT_API_URL, ApiClient, api_url
from sds_agent.ui.data import (
    Banner,
    NodeProgress,
    RunProgress,
    SseDecoder,
    banner_for,
    check_rows,
    component_warnings,
    document_payload,
    gap_rows,
    hazard_views,
    input_rows,
    issue_rows,
    parse_frame,
    verification_of,
)

__all__ = [
    "API_ENV_VAR",
    "DEFAULT_API_URL",
    "ApiClient",
    "Banner",
    "NodeProgress",
    "RunProgress",
    "SseDecoder",
    "api_url",
    "banner_for",
    "check_rows",
    "component_warnings",
    "document_payload",
    "gap_rows",
    "hazard_views",
    "input_rows",
    "issue_rows",
    "parse_frame",
    "verification_of",
]
