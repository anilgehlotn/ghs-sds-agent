"""The HTTP API: health, the evaluation mixtures, classification, runs and the SSE stream.

Local and unauthenticated, serving one full run at a time. ``create_app`` builds it;
``uv run sds-agent serve`` starts it.
"""

from sds_agent.api.app import DEFAULT_RUN_NAME, DOCUMENT_EVENT, MIXTURE_DIR, create_app
from sds_agent.api.classify import classify_mixture
from sds_agent.api.models import (
    ClassifyResponse,
    HealthResponse,
    MixtureSummary,
    ProviderStatus,
    SdsResponse,
    StoredRun,
)
from sds_agent.api.service import (
    GROUNDING_RETRY_SECONDS,
    RUNS_DIR,
    GroundingProvider,
    RunGate,
    RunStore,
    app_version,
    provider_mode,
)
from sds_agent.api.sse import KEEPALIVE_LINE, KEEPALIVE_SECONDS, event_line, with_keepalive

__all__ = [
    "DEFAULT_RUN_NAME",
    "DOCUMENT_EVENT",
    "GROUNDING_RETRY_SECONDS",
    "KEEPALIVE_LINE",
    "KEEPALIVE_SECONDS",
    "MIXTURE_DIR",
    "RUNS_DIR",
    "ClassifyResponse",
    "GroundingProvider",
    "HealthResponse",
    "ProviderStatus",
    "MixtureSummary",
    "RunGate",
    "RunStore",
    "SdsResponse",
    "StoredRun",
    "app_version",
    "classify_mixture",
    "create_app",
    "event_line",
    "provider_mode",
    "with_keepalive",
]
