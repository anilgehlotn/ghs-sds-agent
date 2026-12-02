"""The HTTP client the UI uses. Thin on purpose.

Every number the UI shows comes through here, and nothing here decides anything: no retries
that could hide a refusal, no defaults that could stand in for an answer the server did not
give. A failed call raises, and the app says so where the figure would have been.
"""

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx

from sds_agent.ui.data import SseDecoder

API_ENV_VAR = "SDS_AGENT_API"
DEFAULT_API_URL = "http://127.0.0.1:8000"

STREAM_TIMEOUT_SECONDS = 600.0
"""How long one streamed run may take. A real-LLM run with retries is minutes, not seconds."""

QUICK_TIMEOUT_SECONDS = 30.0
"""For ``/health``, ``/mixtures`` and ``/classify``, none of which waits on a model."""


def api_url() -> str:
    """Where the API is, from the environment the ``ui`` command sets."""
    return os.environ.get(API_ENV_VAR, DEFAULT_API_URL).rstrip("/")


@dataclass
class ApiClient:
    """One UI session's access to the server."""

    base_url: str = ""

    def __post_init__(self) -> None:
        """Fall back to the configured URL when none was given."""
        self.base_url = (self.base_url or api_url()).rstrip("/")

    # ------------------------------------------------------------------ plain requests

    def health(self) -> dict[str, Any]:
        """Server mode, grounding state and whether a run is in progress."""
        return self._get("/health")

    def mixtures(self) -> list[dict[str, Any]]:
        """The evaluation mixtures, so the UI need not know the filenames."""
        found = self._get("/mixtures")
        return list(found) if isinstance(found, list) else []

    def classify(self, mixture: dict[str, Any]) -> dict[str, Any]:
        """The rule engine alone: hazards, label, derivations, data gaps, component lists."""
        with httpx.Client(base_url=self.base_url, timeout=QUICK_TIMEOUT_SECONDS) as client:
            response = client.post("/classify", json=mixture)
            response.raise_for_status()
            return dict(response.json())

    def stored_run(self, run_id: str) -> dict[str, Any]:
        """A finished run, read back from the server's store."""
        return self._get(f"/runs/{run_id}")

    def _get(self, path: str) -> Any:
        """One GET, raising on anything but success."""
        with httpx.Client(base_url=self.base_url, timeout=QUICK_TIMEOUT_SECONDS) as client:
            response = client.get(path)
            response.raise_for_status()
            return response.json()

    # ------------------------------------------------------------------ the stream

    def stream_sds(
        self, mixture: dict[str, Any], name: str = "mixture"
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Run the graph, yielding each Server-Sent Event as it arrives.

        Yielded as it arrives, not collected: the point of the stream is that the UI can draw
        a run in progress, and buffering it would turn a two-minute run into a two-minute
        blank screen.
        """
        decoder = SseDecoder()
        with httpx.Client(base_url=self.base_url, timeout=STREAM_TIMEOUT_SECONDS) as client:
            with client.stream(
                "POST", "/sds/stream", params={"name": name}, json=mixture
            ) as response:
                response.raise_for_status()
                for chunk in response.iter_text():
                    yield from decoder.feed(chunk)


def unreachable_message(error: Exception, base_url: str) -> str:
    """What to tell the user when the server is not there.

    Names the command that starts it: the two processes are started separately, and a UI that
    only said "connection refused" would leave the reader to work out which half is missing.
    """
    return (
        f"Cannot reach the API at {base_url} ({type(error).__name__}). Start it with "
        "`uv run sds-agent serve` in another terminal, or point the UI elsewhere with "
        f"{API_ENV_VAR}."
    )
