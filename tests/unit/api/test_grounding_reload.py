"""Grounding on a long-running server: "none" must not be the answer for ever.

``default_grounding`` caches its answer for the life of the process, which is right for the
CLI — one process, one run — and wrong here. A server started before
``scripts/build_rag_index.py`` ran would keep saying "none, index not built", and every
document it produced would say so untruthfully once the index appeared.

The index in these tests is six fixture chunks; nothing opens the real vector store.
"""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sds_agent.agents.grounding import Grounding
from sds_agent.api import GroundingProvider, create_app
from sds_agent.config import Settings
from tests.unit.agents.test_grounding import _FIXTURE_CHUNKS, _retriever
from tests.unit.api.conftest import M4, mixture_payload


def fixture_grounding() -> Grounding:
    """Grounding over the fixture chunks, with no embedding model and no vector store."""
    return Grounding(retriever=_retriever(_FIXTURE_CHUNKS))


class LateIndex:
    """An index that does not exist yet, and then does.

    The first load and the first reload both find nothing; once ``build()`` is called — the
    operator running the build script while the server is up — a reload finds the index.
    """

    def __init__(self) -> None:
        self.current = Grounding(retriever=None, unavailable_reason="index not built")
        self.built: Grounding | None = None
        self.reloads = 0

    def build(self) -> None:
        """What ``scripts/build_rag_index.py`` finishing looks like from in here."""
        self.built = fixture_grounding()

    def load(self) -> Grounding:
        """The cached answer, as ``default_grounding`` would give it."""
        return self.current

    def reload(self) -> Grounding:
        """Try the index again, picking it up if it is there now."""
        self.reloads += 1
        if self.built is not None:
            self.current = self.built
        return self.current


@pytest.fixture
def late() -> LateIndex:
    """An index built after the server started."""
    return LateIndex()


@pytest.fixture
def client(tmp_path: Path, late: LateIndex) -> Any:
    """A client over an app whose grounding may appear at any time."""
    app = create_app(
        settings=Settings(LLM_PROVIDER="template"),
        runs_dir=tmp_path / "runs",
        grounding=GroundingProvider(loader=late.load, reloader=late.reload, retry_seconds=0.0),
    )
    with TestClient(app) as test_client:
        yield test_client


def test_an_index_built_after_startup_is_picked_up_by_the_next_run(
    client: TestClient, late: LateIndex
) -> None:
    """The scenario the Known issue described, start to finish."""
    assert client.get("/health").json()["grounding"] == "none, index not built"
    before = client.post("/sds", params={"name": M4}, json=mixture_payload(M4)).json()
    assert before["manifest"]["grounding"] == "none, index not built"

    late.build()

    expected = f"Purple Book index ({len(_FIXTURE_CHUNKS)} chunks)"
    assert client.get("/health").json()["grounding"] == expected
    after = client.post("/sds", params={"name": M4}, json=mixture_payload(M4)).json()
    assert after["manifest"]["grounding"] == expected
    assert after["markdown"].count(f"**Grounding:** {expected}") == 1


def test_a_working_index_is_never_reloaded(client: TestClient, late: LateIndex) -> None:
    """It does not change under a running server, and reopening it would churn the store."""
    late.build()
    client.get("/health")
    reloads = late.reloads

    for _ in range(3):
        client.get("/health")
    assert late.reloads == reloads, "no reload once grounding is available"


def test_a_missing_index_is_not_retried_on_every_request(tmp_path: Path) -> None:
    """A missing embedding model costs fastembed's download retries, about 36 s.

    Paying that per request would be worse than running ungrounded, so a failed load is
    retried on a cool-down rather than every time.
    """
    never = LateIndex()
    app = create_app(
        settings=Settings(LLM_PROVIDER="template"),
        runs_dir=tmp_path / "runs",
        grounding=GroundingProvider(loader=never.load, reloader=never.reload, retry_seconds=3600.0),
    )
    with TestClient(app) as client:
        for _ in range(5):
            assert client.get("/health").json()["grounding"] == "none, index not built"

    assert never.reloads == 1, "one attempt, then the cool-down"
