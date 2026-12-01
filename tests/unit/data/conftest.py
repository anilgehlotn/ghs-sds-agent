"""A fake HTTP client backed by recorded responses, so no test touches the network."""

import json
from pathlib import Path
from typing import Any

import pytest

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"


def load_fixture(name: str) -> dict[str, Any]:
    """One recorded response."""
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def fixture_index() -> dict[str, str]:
    """The recorded URL to filename mapping."""
    return load_fixture("index.json")


class FakeHttpClient:
    """Serves recorded responses and refuses anything that was not recorded.

    An unrecorded URL returns None, which is what the real client does for a 404, so the
    fallback paths are exercised rather than hidden. Every requested URL is recorded in
    ``requested`` so tests can assert what was asked for.
    """

    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        index = fixture_index()
        self.responses: dict[str, Any] = {
            url: load_fixture(filename) for url, filename in index.items()
        }
        if responses is not None:
            self.responses.update(responses)
        self.requested: list[str] = []

    def get_json(self, url: str) -> dict[str, Any] | None:
        """The recorded response for a URL, or None when it was not recorded."""
        self.requested.append(url)
        return self.responses.get(url)

    def get_text(self, url: str) -> tuple[str | None, int]:
        """The recorded response as text."""
        payload = self.get_json(url)
        if payload is None:
            return None, 404
        return json.dumps(payload), 200


@pytest.fixture
def fake_client() -> FakeHttpClient:
    """A client over the recorded fixtures."""
    return FakeHttpClient()
