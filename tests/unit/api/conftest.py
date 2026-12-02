"""Fixtures for the API tests: a real app, a temporary run directory, no network.

Template mode, the committed substance snapshot and no index — the state CI runs in. The
grounding provider is replaced with one that loads nothing, so no test opens the real vector
store or downloads an embedding model; the tests about grounding build their own.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from sds_agent.agents.grounding import Grounding
from sds_agent.api import GroundingProvider, create_app
from sds_agent.config import Settings

MIXTURE_DIR = Path("eval/mixtures")

M4 = "m4_sodium_hypochlorite_5"
"""Sodium hypochlorite 5 %: four hazards, two of them by summation, so the responses have
something in them. The same mixture the CLI and the render tests use."""


def mixture_payload(name: str) -> dict[str, Any]:
    """One evaluation mixture as a ``MixtureInput`` request body."""
    data = yaml.safe_load((MIXTURE_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return {"components": data["components"]}


def no_grounding(reason: str = "no index in tests") -> GroundingProvider:
    """A provider that always answers "none", without touching the real index."""
    empty = Grounding(retriever=None, unavailable_reason=reason)
    return GroundingProvider(loader=lambda: empty, reloader=lambda: empty)


@pytest.fixture
def app(tmp_path: Path) -> Any:
    """The application, writing its runs under the test's own directory."""
    return create_app(
        settings=Settings(LLM_PROVIDER="template"),
        runs_dir=tmp_path / "runs",
        grounding=no_grounding(),
    )


@pytest.fixture
def client(app: Any) -> Iterator[TestClient]:
    """A synchronous client over the app, with no server and no sockets."""
    with TestClient(app) as test_client:
        yield test_client
